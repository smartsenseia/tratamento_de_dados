import pandas as pd


class RemovedorOutliersIQR:
    """
    Remove observações consideradas outliers usando o método clássico do
    Intervalo Interquartil (IQR), proposto por John Tukey na década de 1970.

    Fundamento matemático:
        Q1 = primeiro quartil da série (percentil 25) — 25% dos dados
             estão abaixo desse valor.
        Q3 = terceiro quartil (percentil 75) — 75% dos dados estão
             abaixo desse valor.
        IQR = Q3 − Q1 → largura da faixa que contém os 50% centrais.

        Um valor é considerado outlier se cair fora do intervalo:
            [ Q1 − fator · IQR ,  Q3 + fator · IQR ]

        Com o padrão fator = 1,5 (proposto por Tukey), sob hipótese de
        normalidade dos dados esse intervalo cobre aproximadamente 99,3%
        da massa de probabilidade — os valores fora dele são fortemente
        atípicos.

    Por que quartis e não média/desvio-padrão?
        Média e desvio-padrão são estimadores NÃO robustos: um único
        valor extremo os altera arbitrariamente. Consequentemente, os
        próprios outliers que se busca detectar inflam essas estatísticas
        e mascaram-se sob o limiar (fenômeno conhecido como "masking
        effect"). Já os quartis têm ponto de ruptura de 25%: seria
        preciso contaminar mais de um quarto dos dados para invalidá-los.

    Design da classe — padrão ajustar/aplicar (fit/transform):
        A separação em ajustar() e remover() segue o padrão consagrado
        pelo scikit-learn: primeiro APRENDE os parâmetros a partir dos
        dados (limites de cada coluna), depois APLICA esses parâmetros
        para transformar os dados. Isso permite, por exemplo, calcular
        limites em um conjunto de treino e aplicá-los depois em um
        conjunto de teste sem recalcular.

    Regra de exclusão:
        A remoção é CONJUNTIVA por linha: basta um valor fora dos limites
        em UMA das colunas monitoradas para que a linha inteira seja
        descartada. É uma escolha conservadora quanto à integridade
        multivariada do registro, mas pode ser agressiva quando há
        muitas colunas.
    """

    def __init__(self, fator: float = 1.5):
        """
        Parâmetros:
            fator: multiplicador do IQR que define a largura da faixa
                   permitida. Valores usuais:
                     - 1.5 : padrão de Tukey — detecta outliers "moderados"
                     - 3.0 : detecta apenas outliers extremos ("far out")
                     - < 1.5 : filtro mais agressivo (mais linhas removidas)
                     - > 3.0 : filtro mais conservador (poucas removidas)
        """

        # Fator k que aparece na fórmula Q1 − k · IQR e Q3 + k · IQR.
        self.fator = fator

        # Dicionário que armazenará os limites calculados para cada coluna
        # após a chamada de ajustar(). Estrutura resultante:
        #   { "coluna_1": {"q1": ..., "q3": ..., "iqr": ...,
        #                  "limite_inferior": ..., "limite_superior": ...},
        #     "coluna_2": {...},
        #     ... }
        #
        # Começa vazio: o método remover() verifica esse dicionário para
        # saber se o ajuste já foi feito antes de tentar remover.
        self.limites = {}

    def ajustar(self, df: pd.DataFrame, colunas=None):
        """
        FASE DE APRENDIZADO: calcula e armazena os limites de outliers
        para cada coluna, mas NÃO modifica o DataFrame.

        Parâmetros:
            df: DataFrame de referência a partir do qual os limites
                serão calculados.
            colunas: lista opcional de colunas a considerar. Se None,
                     todas as colunas numéricas são usadas.

        Retorna:
            self (a própria instância) — permite encadeamento fluente
            no estilo: removedor.ajustar(df).remover(df).
        """

        # ------------------------------------------------------------------
        # 1) DEFINIÇÃO das colunas a analisar
        # ------------------------------------------------------------------
        # Se o usuário não passou uma lista, seleciona automaticamente
        # todas as colunas numéricas (int, float). Colunas de texto,
        # datetime e categóricas não fazem sentido para quartis.
        if colunas is None:
            colunas = df.select_dtypes(include="number").columns.tolist()

        # ------------------------------------------------------------------
        # 2) REINICIALIZAÇÃO do dicionário de limites
        # ------------------------------------------------------------------
        # Zera limites antes de recalcular. Isso garante que uma segunda
        # chamada de ajustar() com colunas diferentes não deixe resíduos
        # de colunas anteriores — o estado interno reflete SEMPRE o
        # último ajuste feito.
        self.limites = {}

        # ------------------------------------------------------------------
        # 3) CÁLCULO dos limites por coluna
        # ------------------------------------------------------------------
        for coluna in colunas:

            # Coerção numérica defensiva: garante que a série é numérica
            # antes de calcular quartis. Valores não-conversíveis viram
            # NaN, que a função .quantile() ignora automaticamente.
            serie = pd.to_numeric(df[coluna], errors="coerce")

            # Quantis empíricos:
            #   quantile(0.25) → primeiro quartil (Q1)
            #   quantile(0.75) → terceiro quartil (Q3)
            #
            # O pandas usa por padrão interpolação linear entre valores
            # adjacentes da estatística de ordem (equivalente ao "Tipo 7"
            # de Hyndman e Fan). Isso é apropriado para dados numéricos
            # contínuos.
            q1 = serie.quantile(0.25)
            q3 = serie.quantile(0.75)

            # Amplitude interquartil: dispersão dos 50% centrais.
            iqr = q3 - q1

            # Cálculo dos limites conforme a regra de Tukey.
            #   Abaixo de limite_inferior → outlier inferior
            #   Acima de limite_superior  → outlier superior
            limite_inferior = q1 - self.fator * iqr
            limite_superior = q3 + self.fator * iqr

            # Armazena TODAS as estatísticas relevantes no dicionário —
            # não só os limites finais, mas também Q1, Q3 e IQR. Isso é
            # útil para diagnóstico posterior (método resumo()) sem
            # precisar recalcular.
            self.limites[coluna] = {
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "limite_inferior": limite_inferior,
                "limite_superior": limite_superior,
            }

        # Retorna self para permitir chamadas encadeadas.
        # Padrão comum em Python: ajustar(...).remover(...).
        return self

    def remover(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        FASE DE APLICAÇÃO: usa os limites já calculados por ajustar()
        para filtrar o DataFrame, retornando apenas as linhas onde
        TODOS os valores monitorados estão dentro dos limites de suas
        respectivas colunas.

        Parâmetros:
            df: DataFrame a ser filtrado.

        Retorna:
            pd.DataFrame: cópia contendo apenas as linhas preservadas.
        """

        # ------------------------------------------------------------------
        # 1) VALIDAÇÃO da ordem de operações
        # ------------------------------------------------------------------
        # Sem limites calculados, não há como filtrar. Se o usuário
        # chamou remover() antes de ajustar(), o dicionário estará vazio
        # e falhamos explicitamente com mensagem clara.
        #
        # "not self.limites" avalia True quando o dicionário está vazio
        # (idioma Python idiomático para testar "vazio").
        if not self.limites:
            raise ValueError("Execute primeiro o método ajustar(df).")

        # Cópia defensiva: nunca modificar o DataFrame original recebido.
        df_filtrado = df.copy()

        # ------------------------------------------------------------------
        # 2) INICIALIZAÇÃO da máscara booleana
        # ------------------------------------------------------------------
        # Começa com True para TODAS as linhas — assume que nenhuma será
        # removida. A cada coluna analisada, a máscara será restringida
        # com operações AND.
        #
        # É a mesma técnica de construção incremental usada em
        # FiltroSinalExperimental: mais legível que um único AND longo,
        # e permite tratar cada coluna independentemente.
        mascara = pd.Series(True, index=df_filtrado.index)

        # ------------------------------------------------------------------
        # 3) ACUMULAÇÃO da máscara conjuntiva
        # ------------------------------------------------------------------
        # Para cada coluna com limites, calcula quais linhas estão dentro
        # do intervalo permitido e combina com AND na máscara global.
        #
        # Efeito matemático:
        #     m_i = ⋀ (L_inf^(j) ≤ x_{i,j} ≤ L_sup^(j)) para todo j
        #
        # Ou seja: a linha i sobrevive se, e somente se, em CADA coluna
        # j monitorada, seu valor está dentro dos limites daquela
        # coluna. Um único violador basta para eliminar a linha inteira.
        for coluna, limites in self.limites.items():

            # Coerção defensiva (mesma razão do ajustar).
            serie = pd.to_numeric(df_filtrado[coluna], errors="coerce")

            # Testa se o valor está DENTRO do intervalo [inf, sup].
            # Note o uso de parênteses: em pandas, operadores booleanos
            # bit a bit (&, |, ~) têm precedência menor que comparações,
            # exigindo parênteses explícitos em cada comparação —
            # esquecer disso é um erro clássico.
            dentro_limite = (
                (serie >= limites["limite_inferior"]) &
                (serie <= limites["limite_superior"])
            )

            # AND lógico bit a bit entre as máscaras.
            # Uma linha só permanece True se JÁ era True e SE também
            # está dentro do limite desta coluna.
            #
            # Observação: valores NaN geram False na comparação, então
            # linhas com NaN nas colunas monitoradas são AUTOMATICAMENTE
            # removidas. Isso pode ser intencional ou colateral —
            # depende do caso de uso.
            mascara = mascara & dentro_limite

        # ------------------------------------------------------------------
        # 4) APLICAÇÃO da máscara e retorno
        # ------------------------------------------------------------------
        # df[mascara] devolve as linhas onde mascara é True.
        # .copy() garante que o resultado seja um DataFrame independente,
        # evitando o SettingWithCopyWarning em modificações posteriores.
        return df_filtrado[mascara].copy()

    def ajustar_remover(self, df: pd.DataFrame, colunas=None) -> pd.DataFrame:
        """
        MÉTODO DE CONVENIÊNCIA: executa ajustar + remover em uma única
        chamada quando não há necessidade de reutilizar os limites em
        outro DataFrame.

        Equivalente a:
            removedor.ajustar(df, colunas)
            resultado = removedor.remover(df)

        Análogo ao "fit_transform" do scikit-learn: prático para
        pipelines simples em que treino e aplicação acontecem sobre o
        mesmo conjunto de dados.
        """

        self.ajustar(df, colunas)
        return self.remover(df)

    def resumo(self) -> pd.DataFrame:
        """
        Retorna uma tabela pandas com os limites calculados, útil para:
          - inspeção visual dos limiares aplicados a cada variável
          - registro em logs ou relatórios de pipeline
          - depuração quando muitos pontos estão sendo removidos
            (permite ver se alguma coluna tem IQR anormalmente pequeno,
             gerando limites apertados demais)

        Estrutura da tabela retornada:
            linhas    → nomes das colunas monitoradas
            colunas   → q1, q3, iqr, limite_inferior, limite_superior
        """

        # ------------------------------------------------------------------
        # Validação: sem ajuste prévio, não há o que reportar
        # ------------------------------------------------------------------
        if not self.limites:
            raise ValueError("Nenhum limite calculado ainda.")

        # ------------------------------------------------------------------
        # Conversão do dicionário para DataFrame
        # ------------------------------------------------------------------
        # pd.DataFrame(dict_de_dicts) cria um DataFrame em que:
        #   - as chaves do dicionário externo viram COLUNAS
        #   - as chaves dos dicionários internos viram ÍNDICES
        #
        # Como queremos o inverso (colunas monitoradas nas LINHAS e
        # estatísticas nas COLUNAS, ficando mais legível para leitura),
        # aplicamos .T (transposta).
        #
        # Resultado final — algo como:
        #
        #                q1     q3    iqr  limite_inferior  limite_superior
        #   pressao_1  1.2    3.4    2.2            -2.1             6.7
        #   pressao_2  0.5    1.8    1.3            -1.45            3.75
        #   temp_1    22.0   28.0    6.0            13.0            37.0
        return pd.DataFrame(self.limites).T