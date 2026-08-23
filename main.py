import pandas as pd
import re
import os
import sys
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus
from scripts_tratamento.removedor_outliers import RemovedorOutliersIQR
from scripts_tratamento.filtro_colunas import FiltroColunas
from scripts_tratamento.calculador_tempo import CalculadorTempoDias
from scripts_tratamento.filtro_m2_tempo import FiltroM2Tempo
from scripts_tratamento.filtro_sinal import FiltroSinalExperimental

ARQUIVO_ENTRADA = "m1.csv"

DB_HOST = "localhost"
DB_PORT = 3306
DB_USER = "root"
DB_PASS = "P@oli.13061991"
DB_NAME = "membranas"


def selecionar_colunas_outlier(df, colunas_candidatas):
    colunas_excluir = {
        "id",
        "timestamp",
        "tempo_dias",
        "origem",
        "timestamp_anterior",
        "tempo_segundos",
        "delta_segundos",
        "temp_1_anterior",
    }

    colunas_validas = []

    for col in colunas_candidatas:

        if col in colunas_excluir:
            continue

        if col not in df.columns:
            continue

        serie = pd.to_numeric(df[col], errors="coerce")
        percentual_valido = serie.notna().mean()

        if percentual_valido < 0.80:
            print(f"Ignorando '{col}' no IQR: poucos valores numéricos válidos.")
            continue

        q1 = serie.quantile(0.25)
        q3 = serie.quantile(0.75)
        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            print(f"Ignorando '{col}' no IQR: IQR zero ou inválido.")
            continue

        colunas_validas.append(col)

    return colunas_validas


def processar_csv(arquivo_entrada):

    if not os.path.exists(arquivo_entrada):
        print(f"Arquivo não encontrado: {arquivo_entrada}")
        sys.exit(1)

    nome_tabela = os.path.splitext(
        os.path.basename(arquivo_entrada)
    )[0]

    print(f"Tabela de destino: {nome_tabela}")
    print("Lendo CSV...")

    df = pd.read_csv(
        arquivo_entrada,
        sep="/",
        dtype=str,
        engine="python"
    )

    df.columns = [
        c.strip().strip('"')
        for c in df.columns
    ]

    print(f"Linhas lidas: {len(df)}")
    print(f"Colunas lidas inicialmente: {len(df.columns)}")

    df.dropna(axis=1, how="all", inplace=True)
    df.dropna(how="all", inplace=True)

    print("\nFiltrando colunas permitidas...")

    filtro = FiltroColunas()
    filtro.relatorio(df)

    df = filtro.filtrar(df)

    print(f"Colunas após filtro: {len(df.columns)}")
    print(f"Colunas mantidas: {list(df.columns)}")

    print("\nCalculando tempo acumulado em dias...")

    calculador_tempo = CalculadorTempoDias(
        coluna_timestamp="timestamp",
        nome_coluna_saida="tempo_dias"
    )

    df = calculador_tempo.calcular(df)

    print(df[["tempo_dias", "timestamp"]].head(10))
    print("Coluna 'tempo_dias' criada na primeira posição.")
    print(f"Colunas após cálculo de tempo: {list(df.columns)}")

    if nome_tabela.lower() == "m2":
        filtro_m2 = FiltroM2Tempo(
            coluna_tempo="tempo_dias",
            tempo_minimo=13.83,
            reiniciar_tempo=True,
            preencher_lacunas=True,
            limite_lacuna_dias=0.01,
            ref_inicio=6.9,
            ref_fim=10.08
        )

        df = filtro_m2.aplicar(df)

    PADRAO_DATETIME = re.compile(
        r"^\d{4}-\d{2}-\d{2}\s\d{2}:\d{2}:\d{2}(\.\d+)?$"
    )

    colunas_datetime = []

    for col in df.columns:

        amostra = df[col].dropna().head(20)

        if (
            not amostra.empty
            and amostra.apply(
                lambda v: bool(
                    PADRAO_DATETIME.match(
                        str(v).strip()
                    )
                )
            ).all()
        ):
            colunas_datetime.append(col)

    print("\nColunas datetime:")
    print(colunas_datetime)

    colunas_numericas = [
        c for c in df.columns
        if c not in colunas_datetime
    ]

    print("\nConvertendo colunas numéricas...")

    for col in colunas_numericas:

        if col == "origem":
            continue

        serie = (
            df[col]
            .astype(str)
            .str.strip()
        )

        df[col] = pd.to_numeric(
            serie,
            errors="coerce"
        ).round(4)

    print("\nSelecionando colunas válidas para IQR...")

    colunas_outlier = selecionar_colunas_outlier(
        df,
        colunas_numericas
    )

    print(f"Colunas usadas no IQR: {colunas_outlier}")

    if colunas_outlier:

        print("\nRemovendo outliers pelo método IQR...")

        linhas_antes = len(df)

        removedor = RemovedorOutliersIQR(fator=1.5)

        df = removedor.ajustar_remover(
            df,
            colunas=colunas_outlier
        )

        linhas_depois = len(df)

        print(f"Linhas antes da remoção de outliers : {linhas_antes}")
        print(f"Linhas depois da remoção de outliers: {linhas_depois}")
        print(f"Linhas removidas                   : {linhas_antes - linhas_depois}")

        print("\nResumo dos limites IQR:")
        print(removedor.resumo())

    else:
        print("\nNenhuma coluna válida para remoção de outliers. Etapa ignorada.")

    print("\nAplicando filtro de sinal experimental...")

    colunas_filtro_sinal = [
        "fluxo_permeado",
        "condhot",
        "sec",
        "gor",
        "temp_1",
        "temp_2",
        "temp_3",
        "temp_4",
        "pressao_1",
        "pressao_3",
        "pressao_5"
    ]

    colunas_filtro_sinal = [
        c for c in colunas_filtro_sinal
        if c in df.columns
    ]

    if nome_tabela.lower() == "m2":

        print("Usando filtro por faixas específico para M2.")

        filtro_sinal = FiltroSinalExperimental(
            colunas=colunas_filtro_sinal,
            preservar_originais=True,
            coluna_tempo="tempo_dias",
            configuracoes_por_faixa=[
                {
                    "inicio": 0,
                    "fim": 15,
                    "janela_mediana": 301,
                    "janela_media": 301,
                    "fator_desvio": 2.0
                },
                {
                    "inicio": 15,
                    "fim": None,
                    "janela_mediana": 1501,
                    "janela_media": 1501,
                    "fator_desvio": 1.5
                }
            ]
        )

    else:

        print("Usando filtro padrão para membranas diferentes de M2.")

        filtro_sinal = FiltroSinalExperimental(
            colunas=colunas_filtro_sinal,
            janela_mediana=301,
            janela_media=301,
            fator_desvio=2.0,
            preservar_originais=True
        )

    df = filtro_sinal.aplicar(df)

    print("Filtro de sinal aplicado.")
    print(f"Colunas filtradas: {colunas_filtro_sinal}")

    senha = quote_plus(DB_PASS)

    url_sem_db = (
        f"mysql+pymysql://{DB_USER}:{senha}"
        f"@{DB_HOST}:{DB_PORT}"
    )

    url_com_db = (
        f"mysql+pymysql://{DB_USER}:{senha}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )

    print("\nConectando ao MySQL...")

    engine_sem_db = create_engine(
        url_sem_db,
        connect_args={"charset": "utf8mb4"}
    )

    with engine_sem_db.connect() as conn:

        conn.execute(
            text(
                f"""
                CREATE DATABASE IF NOT EXISTS `{DB_NAME}`
                CHARACTER SET utf8mb4
                COLLATE utf8mb4_unicode_ci
                """
            )
        )

        conn.commit()

    engine_sem_db.dispose()

    print(f"Banco '{DB_NAME}' pronto.")

    engine = create_engine(
        url_com_db,
        connect_args={"charset": "utf8mb4"}
    )

    print(f"Salvando tabela '{nome_tabela}'...")

    df.to_sql(
        nome_tabela,
        engine,
        if_exists="replace",
        index=False,
        chunksize=5000
    )

    engine.dispose()

    print("\nConcluído!")
    print(f"Banco : {DB_NAME}")
    print(f"Tabela: {nome_tabela}")
    print(f"Linhas: {len(df)}")
    print(f"Colunas finais: {list(df.columns)}")


if __name__ == "__main__":

    pasta_script = os.path.dirname(
        os.path.abspath(__file__)
    )

    entrada = os.path.join(
        pasta_script,
        ARQUIVO_ENTRADA
    )

    processar_csv(entrada)