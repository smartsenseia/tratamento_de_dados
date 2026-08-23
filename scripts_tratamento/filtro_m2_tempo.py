import pandas as pd


class FiltroM2Tempo:

    def __init__(
        self,
        coluna_tempo="tempo_dias",
        tempo_minimo=13.83,
        reiniciar_tempo=True,
        preencher_lacunas=True,
        limite_lacuna_dias=0.01,
        ref_inicio=6.9,
        ref_fim=10.08
    ):
        self.coluna_tempo = coluna_tempo
        self.tempo_minimo = tempo_minimo
        self.reiniciar_tempo = reiniciar_tempo
        self.preencher_lacunas = preencher_lacunas
        self.limite_lacuna_dias = limite_lacuna_dias
        self.ref_inicio = ref_inicio
        self.ref_fim = ref_fim

    def aplicar(self, df):

        if self.coluna_tempo not in df.columns:
            raise ValueError(
                f"Coluna '{self.coluna_tempo}' não encontrada."
            )

        df_saida = df.copy()

        df_saida[self.coluna_tempo] = pd.to_numeric(
            df_saida[self.coluna_tempo],
            errors="coerce"
        )

        df_saida = df_saida.dropna(subset=[self.coluna_tempo])
        df_saida = df_saida.sort_values(self.coluna_tempo).reset_index(drop=True)

        linhas_antes = len(df_saida)

        df_saida = df_saida[
            df_saida[self.coluna_tempo] >= self.tempo_minimo
        ].copy()

        linhas_depois_corte = len(df_saida)

        if self.reiniciar_tempo and linhas_depois_corte > 0:
            tempo_inicial = df_saida[self.coluna_tempo].min()

            df_saida[self.coluna_tempo] = (
                df_saida[self.coluna_tempo] - tempo_inicial
            ).round(8)

        linhas_antes_preenchimento = len(df_saida)

        if self.preencher_lacunas and len(df_saida) > 1:
            df_saida = self._preencher_lacunas_com_referencia(df_saida)

        linhas_depois_preenchimento = len(df_saida)

        print("\nFiltro específico M2 aplicado:")
        print(f"Removendo dados com {self.coluna_tempo} < {self.tempo_minimo}")
        print(f"Linhas antes do corte : {linhas_antes}")
        print(f"Linhas depois do corte: {linhas_depois_corte}")
        print(f"Removidas no corte    : {linhas_antes - linhas_depois_corte}")

        if self.reiniciar_tempo and linhas_depois_corte > 0:
            print(f"Tempo reiniciado em zero pela coluna '{self.coluna_tempo}'.")

        if self.preencher_lacunas:
            print("\nPreenchimento de lacunas com bloco de referência:")
            print(f"Referência usada: {self.ref_inicio} a {self.ref_fim} dias")
            print(f"Linhas antes do preenchimento : {linhas_antes_preenchimento}")
            print(f"Linhas depois do preenchimento: {linhas_depois_preenchimento}")
            print(f"Linhas criadas                : {linhas_depois_preenchimento - linhas_antes_preenchimento}")

        return df_saida

    def _preencher_lacunas_com_referencia(self, df):

        df = df.sort_values(self.coluna_tempo).reset_index(drop=True)

        referencia = df[
            (df[self.coluna_tempo] >= self.ref_inicio) &
            (df[self.coluna_tempo] <= self.ref_fim)
        ].copy()

        if referencia.empty:
            print(
                f"\nAviso: não há dados entre {self.ref_inicio} e {self.ref_fim}. "
                "Preenchimento ignorado."
            )
            return df

        tempo_ref_inicial = referencia[self.coluna_tempo].min()
        referencia["_tempo_relativo_ref"] = (
            referencia[self.coluna_tempo] - tempo_ref_inicial
        )

        novas_linhas = []

        for i in range(len(df) - 1):

            linha_atual = df.iloc[i].copy()
            linha_proxima = df.iloc[i + 1].copy()

            novas_linhas.append(linha_atual)

            tempo_atual = float(linha_atual[self.coluna_tempo])
            tempo_proximo = float(linha_proxima[self.coluna_tempo])

            lacuna = tempo_proximo - tempo_atual

            if lacuna > self.limite_lacuna_dias:

                inicio_lacuna = tempo_atual
                fim_lacuna = tempo_proximo
                duracao_lacuna = fim_lacuna - inicio_lacuna

                bloco = referencia[
                    referencia["_tempo_relativo_ref"] < duracao_lacuna
                ].copy()

                if bloco.empty:
                    continue

                for _, linha_ref in bloco.iterrows():

                    linha_nova = linha_ref.copy()

                    novo_tempo = (
                        inicio_lacuna
                        + float(linha_ref["_tempo_relativo_ref"])
                    )

                    if novo_tempo <= inicio_lacuna:
                        continue

                    if novo_tempo >= fim_lacuna:
                        continue

                    linha_nova[self.coluna_tempo] = round(novo_tempo, 8)

                    if "_tempo_relativo_ref" in linha_nova.index:
                        linha_nova = linha_nova.drop("_tempo_relativo_ref")

                    novas_linhas.append(linha_nova)

        novas_linhas.append(df.iloc[-1].copy())

        df_preenchido = pd.DataFrame(novas_linhas)

        if "_tempo_relativo_ref" in df_preenchido.columns:
            df_preenchido.drop(columns=["_tempo_relativo_ref"], inplace=True)

        df_preenchido = df_preenchido.sort_values(
            self.coluna_tempo
        ).reset_index(drop=True)

        return df_preenchido