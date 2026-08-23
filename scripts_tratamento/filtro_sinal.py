import pandas as pd


class FiltroSinalExperimental:
    """
    Filtra séries temporais experimentais aplicando, em sequência, dois
    operadores independentes a cada coluna selecionada:

        1) HAMPEL (variante): detecta e substitui valores anômalos locais
           usando estatísticas robustas (mediana e desvio absoluto mediano)
           dentro de uma janela deslizante.

        2) MÉDIA MÓVEL: suaviza o sinal já livre de picos aplicando uma
           média aritmética centrada.

    Notação matemática (para referência ao ler o código):
        - m_i    : mediana local em torno do índice i
        - MAD_i  : desvio absoluto mediano local
        - f      : fator de decisão (fator_desvio) para sinalizar outliers
        - w      : tamanho da janela do Hampel (janela_mediana)
        - w_m    : tamanho da janela da média móvel (janela_media)

    Motivação da ordem:
        Se aplicássemos a média móvel diretamente sobre o sinal bruto, os
        picos espúrios seriam ESPALHADOS pela janela de média (cada spike
        contaminaria w_m amostras vizinhas). Removê-los antes com o Hampel
        preserva o sinal limpo antes da suavização final.

    Filtragem por faixas (opcional):
        O método pode ser configurado para usar parâmetros diferentes em
        intervalos diferentes do eixo temporal — útil quando o sinal muda
        de regime dinâmico ao longo do experimento (transitórios,
        estacionário, etc).
    """

    def __init__(
        self,
        colunas=None,
        janela_mediana=301,
        janela_media=301,
        fator_desvio=3.0,
        preservar_originais=True,
        sufixo="_filtrado",
        coluna_tempo=None,
        configuracoes_por_faixa=None
    ):
        """
        Parâmetros:
            colunas: lista de colunas a filtrar. Se None, todas as
                     colunas numéricas do DataFrame serão processadas.

            janela_mediana: tamanho w da janela do estágio Hampel.
                            Deve ser IMPAR para centralização exata.
                            Padrão 301 (aproximadamente ±150 amostras
                            em torno de cada ponto). Janelas maiores
                            trazem mais robustez, mas suavizam mudanças
                            genuínas rápidas.

            janela_media: tamanho w_m da janela da média móvel.
                          Também idealmente ímpar. Padrão 301.
                          Quanto maior, maior a atenuação de ruído e
                          maior a distorção de bordas transitórias.

            fator_desvio: fator f do critério |x_i − m_i| > f · MAD_i.
                          Valores baixos → filtro mais agressivo (marca
                          mais pontos como outlier). Valores altos →
                          filtro mais conservador.

                          Nota: no Hampel canônico, o critério inclui
                          uma constante de consistência c ≈ 1,4826 que
                          NÃO é aplicada aqui. Assim, f=3.0 neste código
                          equivale a apenas ~2σ robustos, não 3σ.

            preservar_originais: se True, cria novas colunas com sufixo
                                 (ex: 'pressao_1_filtrado') preservando
                                 as originais. Útil para comparação
                                 antes/depois. Se False, sobrescreve.

            sufixo: string acrescentada ao nome da coluna filtrada
                    quando preservar_originais=True.

            coluna_tempo: nome da coluna que define o eixo temporal
                          (usualmente 'tempo_dias'). SÓ é usada no modo
                          por faixas.

            configuracoes_por_faixa: lista de dicionários definindo
                                     intervalos [inicio, fim) e
                                     parâmetros próprios para cada
                                     faixa. Se None, o filtro é aplicado
                                     uniformemente à série inteira.

                                     Exemplo:
                                        [
                                          {"inicio": 0, "fim": 15,
                                           "janela_mediana": 301,
                                           "fator_desvio": 2.0},
                                          {"inicio": 15, "fim": None,
                                           "janela_mediana": 1501,
                                           "fator_desvio": 1.5}
                                        ]
        """

        # Armazena todos os parâmetros como atributos de instância. Cada
        # instância da classe pode ter uma configuração diferente.
        self.colunas = colunas
        self.janela_mediana = janela_mediana
        self.janela_media = janela_media
        self.fator_desvio = fator_desvio
        self.preservar_originais = preservar_originais
        self.sufixo = sufixo
        self.coluna_tempo = coluna_tempo
        self.configuracoes_por_faixa = configuracoes_por_faixa

    def aplicar(self, df):
        """
        Método público principal: aplica o filtro ao DataFrame.

        Decide automaticamente entre:
          - Aplicação uniforme (mesmos parâmetros para toda a série);
          - Aplicação por faixas temporais (parâmetros por trecho).

        Retorna um NOVO DataFrame com as colunas filtradas.
        """

        # Cópia defensiva: nunca modificar o DataFrame original recebido.
        df_saida = df.copy()

        # ------------------------------------------------------------------
        # 1) DEFINIÇÃO das colunas a processar
        # ------------------------------------------------------------------
        # Se o usuário não especificou uma lista, o padrão é filtrar
        # TODAS as colunas numéricas do DataFrame. select_dtypes com
        # include="number" pega automaticamente int e float, ignorando
        # colunas de texto, datetime, categóricas, etc.
        if self.colunas is None:
            colunas_processar = (
                df_saida
                .select_dtypes(include="number")
                .columns
                .tolist()
            )
        else:
            # Se o usuário forneceu uma lista, filtramos apenas as
            # colunas que EFETIVAMENTE existem no DataFrame. Isso
            # torna o método tolerante a listas genéricas — não gera
            # erro se alguma coluna esperada estiver ausente.
            colunas_processar = [
                c for c in self.colunas
                if c in df_saida.columns
            ]

        # ------------------------------------------------------------------
        # 2) DECISÃO entre modo uniforme e modo por faixas
        # ------------------------------------------------------------------
        # O modo por faixas só é ativado se as TRÊS condições forem
        # verdadeiras simultaneamente:
        #   - configuracoes_por_faixa foi definido (não é None)
        #   - coluna_tempo foi definida (sabemos qual é o eixo temporal)
        #   - essa coluna realmente existe no DataFrame
        #
        # Se qualquer uma falhar, cai no modo uniforme (mais simples).
        if (
            self.configuracoes_por_faixa is not None
            and self.coluna_tempo is not None
            and self.coluna_tempo in df_saida.columns
        ):
            # Delega para o método privado especializado e retorna
            # imediatamente. Note o "return" — o restante do método
            # (modo uniforme) não será executado.
            return self._aplicar_por_faixas(
                df_saida,
                colunas_processar
            )

        # ------------------------------------------------------------------
        # 3) MODO UNIFORME: aplica o filtro com os mesmos parâmetros
        #    à série inteira, coluna por coluna
        # ------------------------------------------------------------------
        for coluna in colunas_processar:

            # Chama o motor de filtragem (método privado que faz o
            # trabalho estatístico pesado — ver _filtrar_serie abaixo).
            serie_filtrada = self._filtrar_serie(
                df_saida[coluna],
                self.janela_mediana,
                self.janela_media,
                self.fator_desvio
            )

            # Decisão sobre onde colocar o resultado: em coluna nova
            # (preservando a original) ou sobrescrevendo.
            if self.preservar_originais:
                df_saida[f"{coluna}{self.sufixo}"] = serie_filtrada
            else:
                df_saida[coluna] = serie_filtrada

        return df_saida

    def _aplicar_por_faixas(self, df, colunas_processar):
        """
        Método privado (nome começa com _) que implementa a filtragem
        por faixas temporais.

        Ideia:
            Para cada coluna, e para cada faixa temporal definida,
            aplica o filtro APENAS ao trecho que cai naquela faixa,
            usando os parâmetros específicos daquela faixa. As saídas
            de cada trecho são concatenadas na coluna de saída.

        Assim, um sinal com transiente rápido no início e regime
        estacionário depois pode ter janelas curtas no início
        (preservando dinâmica) e janelas longas depois (maximizando
        suavização).
        """

        df_saida = df.copy()

        # ------------------------------------------------------------------
        # Garante que a coluna de tempo seja numérica
        # ------------------------------------------------------------------
        # As comparações "tempo >= inicio" exigem tipo numérico. Se
        # algum valor não puder ser convertido, vira NaN (errors="coerce"),
        # e a comparação com esse NaN retornará False — o ponto ficará
        # fora de todas as faixas.
        df_saida[self.coluna_tempo] = pd.to_numeric(
            df_saida[self.coluna_tempo],
            errors="coerce"
        )

        # ------------------------------------------------------------------
        # Processa cada coluna independentemente
        # ------------------------------------------------------------------
        for coluna in colunas_processar:

            # Define o nome da coluna de saída (com sufixo ou não).
            coluna_saida = (
                f"{coluna}{self.sufixo}"
                if self.preservar_originais
                else coluna
            )

            # Inicializa a coluna de saída inteiramente como NA. As
            # faixas irão preenchendo os trechos correspondentes.
            # Pontos que não caírem em NENHUMA faixa permanecerão NA
            # (por design — o usuário decide onde aplicar o filtro).
            df_saida[coluna_saida] = pd.NA

            # --------------------------------------------------------------
            # Processa cada faixa temporal definida na configuração
            # --------------------------------------------------------------
            for config in self.configuracoes_por_faixa:

                # Extrai limites temporais da faixa. Se algum limite
                # for None, é ignorado na construção da máscara —
                # inicio=None significa "sem limite inferior",
                # fim=None significa "até o fim da série".
                inicio = config.get("inicio", None)
                fim = config.get("fim", None)

                # Extrai os parâmetros de filtragem específicos desta
                # faixa. Se algum não estiver definido no dicionário,
                # usa o valor padrão da instância como fallback.
                # É o padrão "usar o específico, mas cair no genérico
                # quando não fornecido".
                janela_mediana = config.get(
                    "janela_mediana",
                    self.janela_mediana
                )

                janela_media = config.get(
                    "janela_media",
                    self.janela_media
                )

                fator_desvio = config.get(
                    "fator_desvio",
                    self.fator_desvio
                )

                # ----------------------------------------------------------
                # Construção da máscara booleana da faixa
                # ----------------------------------------------------------
                # Começa com True para todos os índices e vai restringindo
                # conforme os limites definidos. É uma técnica clássica de
                # construção incremental de filtros booleanos: mais legível
                # que uma expressão longa com múltiplos AND encadeados.
                mascara = pd.Series(
                    True,
                    index=df_saida.index
                )

                # Se há limite inferior, só mantém pontos com tempo >= inicio
                if inicio is not None:
                    mascara = mascara & (
                        df_saida[self.coluna_tempo] >= inicio
                    )

                # Se há limite superior, só mantém pontos com tempo < fim.
                # Note a assimetria: [inicio, fim) — inclui o início mas
                # exclui o fim. Isso garante que faixas consecutivas não
                # se sobreponham no ponto de fronteira.
                if fim is not None:
                    mascara = mascara & (
                        df_saida[self.coluna_tempo] < fim
                    )

                # Se a máscara não capturou nenhum ponto (faixa vazia,
                # possivelmente por má configuração), pula para a próxima.
                # Evita erros de "série vazia" no filtro.
                if not mascara.any():
                    continue

                # ----------------------------------------------------------
                # Extrai o trecho, filtra e escreve no lugar correto
                # ----------------------------------------------------------
                # .loc[mascara, coluna] devolve apenas os valores da faixa,
                # preservando os índices originais do DataFrame.
                serie_trecho = df_saida.loc[
                    mascara,
                    coluna
                ]

                # Filtra o trecho com os parâmetros específicos da faixa.
                serie_filtrada = self._filtrar_serie(
                    serie_trecho,
                    janela_mediana,
                    janela_media,
                    fator_desvio
                )

                # Escreve os valores filtrados de volta nas posições
                # corretas da coluna de saída.
                #
                # Detalhe importante: usamos serie_filtrada.VALUES
                # (array numpy), não a Series. Isso porque a atribuição
                # via .loc alinha por índice, e a série filtrada
                # herda os mesmos índices do trecho — passar .values
                # evita qualquer confusão de alinhamento e é
                # explicitamente posicional.
                df_saida.loc[
                    mascara,
                    coluna_saida
                ] = serie_filtrada.values

            # --------------------------------------------------------------
            # Após processar todas as faixas, normaliza o tipo da coluna
            # --------------------------------------------------------------
            # A inicialização com pd.NA e as escritas posteriores podem
            # deixar a coluna com dtype "object" (misturado). Coagimos
            # explicitamente para numérico e arredondamos a 4 casas
            # decimais — mesma quantização usada em outras etapas do
            # pipeline, para consistência.
            df_saida[coluna_saida] = pd.to_numeric(
                df_saida[coluna_saida],
                errors="coerce"
            ).round(4)

        return df_saida

    def _filtrar_serie(
        self,
        serie,
        janela_mediana,
        janela_media,
        fator_desvio
    ):
        """
        Motor estatístico da classe: aplica Hampel + média móvel a UMA
        única série pandas.

        Este é o coração do filtro. Todo o resto da classe é infraestrutura
        (seleção de colunas, iteração, gerenciamento de faixas) — o
        conteúdo matemático está aqui.

        Fluxo:
            1. Coerção numérica de segurança
            2. Cálculo da mediana local (janela deslizante)
            3. Cálculo do MAD local (desvio absoluto mediano)
            4. Marcação dos outliers via critério robusto
            5. Interpolação linear nos pontos marcados
            6. Suavização por média móvel
        """

        # ------------------------------------------------------------------
        # 1) Coerção numérica defensiva
        # ------------------------------------------------------------------
        # Garante que a série seja numérica. Se algum valor não puder ser
        # convertido, vira NaN. Esse passo já pode ter sido feito antes
        # no pipeline, mas repetir aqui torna o método autossuficiente
        # e utilizável em qualquer contexto.
        serie = pd.to_numeric(
            serie,
            errors="coerce"
        )

        # ------------------------------------------------------------------
        # 2) MEDIANA LOCAL (janela deslizante centrada)
        # ------------------------------------------------------------------
        # Para cada ponto i, calcula a mediana dos valores em torno de i,
        # dentro de uma janela de largura janela_mediana.
        #
        # Matematicamente: m_i = mediana({ x_j : j ∈ W_i })
        #
        # Parâmetros do .rolling():
        #   - window=janela_mediana: tamanho da janela (ex: 301 pontos).
        #   - center=True: janela CENTRADA em cada ponto (150 antes,
        #                  150 depois, para janela=301). Se fosse False,
        #                  a janela seria "backward-looking" e o filtro
        #                  introduziria atraso.
        #   - min_periods=1: nas bordas, onde não há a janela completa,
        #                    calcula com o que estiver disponível
        #                    (mesmo que seja apenas 1 valor). Sem isso,
        #                    as primeiras e últimas 150 amostras
        #                    ficariam NaN.
        #
        # A mediana é escolhida (em vez da média) porque é ROBUSTA:
        # um ou poucos valores extremos dentro da janela não afetam
        # significativamente seu valor.
        mediana_local = (
            serie
            .rolling(
                window=janela_mediana,
                center=True,
                min_periods=1
            )
            .median()
        )

        # ------------------------------------------------------------------
        # 3) DESVIO ABSOLUTO MEDIANO LOCAL (MAD)
        # ------------------------------------------------------------------
        # Quantifica a dispersão local de forma robusta. Interpretação:
        # "Tipicamente, quão longe da mediana local os pontos ficam?"
        #
        # Cálculo em duas etapas:
        #   (a) (serie - mediana_local).abs():
        #       para cada ponto, calcula o desvio absoluto em relação
        #       à mediana local NO MESMO PONTO — |x_i − m_i|.
        #   (b) .rolling(...).median():
        #       aplica a mediana deslizante sobre esses desvios.
        #
        # Nota técnica: o MAD clássico define
        #     MAD_i = mediana({|x_j − m_i| : x_j ∈ W_i})
        # onde m_i é FIXO dentro da janela. A implementação aqui
        # calcula
        #     MAD_i = mediana({|x_j − m_j| : x_j ∈ W_i})
        # com m_j variando. É uma aproximação computacionalmente
        # eficiente e numericamente próxima do MAD canônico quando
        # a mediana local não varia bruscamente na janela.
        #
        # Por que o MAD e não o desvio-padrão? Porque desvio-padrão é
        # inflado pelos próprios outliers que queremos detectar
        # (efeito de mascaramento). O MAD tem ponto de ruptura 50%:
        # metade dos dados poderia ser contaminada que ainda daria
        # uma estimativa razoável.
        desvio_local = (
            (serie - mediana_local)
            .abs()
            .rolling(
                window=janela_mediana,
                center=True,
                min_periods=1
            )
            .median()
        )

        # ------------------------------------------------------------------
        # 4) LIMIAR DE DECISÃO
        # ------------------------------------------------------------------
        # Um ponto é considerado outlier se seu desvio da mediana local
        # for maior que fator_desvio vezes o MAD local:
        #     |x_i − m_i| > f · MAD_i
        #
        # Cuidado com a interpretação de f:
        #   - No Hampel CANÔNICO, o critério é |x_i − m_i| > n_σ · c · MAD_i
        #     com c ≈ 1,4826 (constante de consistência com a normal).
        #   - Aqui a constante c está AUSENTE.
        #   - Portanto f=3.0 neste código equivale a apenas 3/1,4826 ≈ 2σ
        #     robustos, e não a 3σ como seria a intuição imediata.
        limite = fator_desvio * desvio_local

        # ------------------------------------------------------------------
        # 5) MARCAÇÃO dos outliers como NaN
        # ------------------------------------------------------------------
        # .mask(condicao) substitui por NaN todos os pontos onde a
        # condição é verdadeira. Aqui, marca os pontos que excedem o
        # limiar como "ausentes", removendo-os da série para posterior
        # preenchimento.
        serie_sem_spike = serie.mask(
            (serie - mediana_local).abs() > limite
        )

        # ------------------------------------------------------------------
        # 6) INTERPOLAÇÃO LINEAR dos pontos removidos
        # ------------------------------------------------------------------
        # Preenche os NaN (tanto os originais quanto os introduzidos
        # pelo mask) usando interpolação linear entre os vizinhos
        # válidos mais próximos.
        #
        # Fórmula aplicada em cada NaN:
        #     x̂_i = x_a + (x_b − x_a) · (i − a) / (b − a)
        # onde a e b são os índices dos vizinhos válidos anterior
        # e posterior, respectivamente.
        #
        # limit_direction="both": também extrapola nas BORDAS. Se
        # a série começar ou terminar com NaN, propaga o valor válido
        # mais próximo. Sem essa opção, NaNs de borda permaneceriam
        # NaN.
        #
        # Observação: a formulação clássica do Hampel substituiria
        # os outliers pela MEDIANA LOCAL, não por interpolação linear.
        # A escolha aqui produz transições mais suaves em sinais
        # contínuos, mas pode ser menos estável em regiões com muitos
        # outliers consecutivos.
        serie_sem_spike = (
            serie_sem_spike
            .interpolate(
                method="linear",
                limit_direction="both"
            )
        )

        # ------------------------------------------------------------------
        # 7) SUAVIZAÇÃO por média móvel centrada
        # ------------------------------------------------------------------
        # Segundo estágio: aplica média aritmética deslizante para
        # atenuar o ruído de banda larga remanescente.
        #
        # Matematicamente: y_i = (1/w_m) · Σ x̂_j , j ∈ W_i^m
        #
        # Trata-se de uma convolução com um núcleo retangular (boxcar)
        # de largura w_m. É um filtro passa-baixa linear, invariante no
        # tempo (no interior da série) e de FASE ZERO (por ser centrado,
        # não introduz atraso). A frequência de corte a -3 dB fica em
        # aproximadamente 0,443 / w_m ciclos por amostra.
        #
        # Como a etapa anterior removeu os picos, a média não os
        # espalha. Se a média fosse aplicada diretamente sobre o sinal
        # bruto, cada pico contaminaria w_m amostras vizinhas.
        #
        # .round(4): quantização a 4 casas decimais para consistência
        # com o restante do pipeline.
        serie_filtrada = (
            serie_sem_spike
            .rolling(
                window=janela_media,
                center=True,
                min_periods=1
            )
            .mean()
            .round(4)
        )

        return serie_filtrada