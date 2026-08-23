import pandas as pd


class CalculadorTempoDias:
    """
    Converte uma coluna de carimbos de tempo (timestamps) em uma variável
    escalar de tempo transcorrido, medido em dias, contado a partir do
    primeiro registro da série.

    Exemplo:
        Se o primeiro timestamp for '2024-01-01 00:00:00' e o segundo for
        '2024-01-01 12:00:00', a saída será 0.0 e 0.5, respectivamente
        (meio dia de diferença = 0,5 dias).

    Motivação:
        Trabalhar com uma variável numérica de tempo (float) é muito mais
        conveniente para análises, gráficos e filtragens por faixas do que
        trabalhar diretamente com objetos datetime.
    """

    def __init__(
        self,
        coluna_timestamp="timestamp",
        nome_coluna_saida="tempo_dias"
    ):
        # Nome da coluna do DataFrame que contém os timestamps de origem.
        # Valor padrão: "timestamp".
        self.coluna_timestamp = coluna_timestamp

        # Nome da nova coluna que será criada com o tempo em dias.
        # Valor padrão: "tempo_dias".
        self.nome_coluna_saida = nome_coluna_saida

    def calcular(self, df):
        """
        Executa o cálculo do tempo em dias sobre o DataFrame recebido
        e retorna um NOVO DataFrame com a coluna adicionada.

        Parâmetros:
            df (pd.DataFrame): DataFrame de entrada, que deve conter
                               a coluna de timestamps.

        Retorna:
            pd.DataFrame: cópia do DataFrame original com a coluna
                          'tempo_dias' inserida na primeira posição.
        """

        # ------------------------------------------------------------------
        # 1) VALIDAÇÃO: a coluna de timestamp existe no DataFrame?
        # ------------------------------------------------------------------
        # Se o usuário passou um DataFrame sem a coluna esperada, é melhor
        # falhar imediatamente com uma mensagem clara do que deixar o erro
        # explodir em algum ponto adiante, o que dificultaria o diagnóstico.
        if self.coluna_timestamp not in df.columns:
            raise ValueError(
                f"Coluna '{self.coluna_timestamp}' não encontrada. "
                f"Colunas disponíveis: {list(df.columns)}"
            )

        # ------------------------------------------------------------------
        # 2) CÓPIA DEFENSIVA do DataFrame
        # ------------------------------------------------------------------
        # Criamos uma cópia para não modificar o DataFrame original passado
        # pelo usuário. Isso evita efeitos colaterais indesejados — quem
        # chamou o método continua com seu DataFrame intacto.
        df_saida = df.copy()

        # ------------------------------------------------------------------
        # 3) CONVERSÃO da coluna de timestamps para o tipo datetime
        # ------------------------------------------------------------------
        # Os timestamps podem chegar como strings (ex: "2024-01-01 08:30:00").
        # Precisamos convertê-los para o tipo datetime nativo do pandas para
        # poder realizar operações aritméticas (subtração, diferença, etc).
        #
        # errors="coerce": se algum valor não puder ser interpretado como
        # data válida, ele vira NaT (Not a Time, equivalente a NaN para
        # datas) em vez de gerar uma exceção. Isso é mais robusto contra
        # dados sujos.
        df_saida[self.coluna_timestamp] = pd.to_datetime(
            df_saida[self.coluna_timestamp],
            errors="coerce"
        )

        # ------------------------------------------------------------------
        # 4) VALIDAÇÃO: pelo menos um timestamp foi convertido com sucesso?
        # ------------------------------------------------------------------
        # Se TODOS os valores viraram NaT, significa que a coluna não
        # continha datas válidas em formato reconhecível. Nesse caso não há
        # como calcular o tempo — abortamos com mensagem explicativa.
        if df_saida[self.coluna_timestamp].isna().all():
            raise ValueError(
                f"A coluna '{self.coluna_timestamp}' não pôde ser convertida para datetime."
            )

        # ------------------------------------------------------------------
        # 5) DEFINIÇÃO do instante de referência (tempo zero)
        # ------------------------------------------------------------------
        # Tomamos o PRIMEIRO timestamp da coluna como marco zero. Todos os
        # demais serão calculados relativamente a ele.
        #
        # Observação importante: iloc[0] pega o primeiro registro na ordem
        # física do DataFrame. Se a série não estiver ordenada
        # cronologicamente, o "zero" pode não ser o timestamp mais antigo.
        # Assume-se, portanto, que os dados já vêm em ordem temporal.
        tempo_inicial = df_saida[self.coluna_timestamp].iloc[0]

        # ------------------------------------------------------------------
        # 6) CÁLCULO do tempo transcorrido em dias
        # ------------------------------------------------------------------
        # Etapa a etapa:
        #
        #   (df_saida[self.coluna_timestamp] - tempo_inicial)
        #       → subtrai o tempo inicial de cada timestamp,
        #         produzindo uma série de Timedelta (intervalos de tempo).
        #
        #   .dt.total_seconds()
        #       → converte cada Timedelta para o total de segundos
        #         (número decimal, permite frações de segundo).
        #
        #   / 86400
        #       → divide por 86400 (número de segundos em um dia)
        #         para converter de segundos para dias.
        #
        # Matematicamente: τ_i = (t_i − t_1) / 86400
        tempo_dias = (
            df_saida[self.coluna_timestamp] - tempo_inicial
        ).dt.total_seconds() / 86400

        # ------------------------------------------------------------------
        # 7) IDEMPOTÊNCIA: se a coluna de saída já existir, remove-a
        # ------------------------------------------------------------------
        # Se o usuário chamar calcular() duas vezes sobre um DataFrame que
        # já foi processado antes, precisamos evitar conflito de nomes.
        # Removemos a coluna antiga para que a nova possa ser inserida.
        if self.nome_coluna_saida in df_saida.columns:
            df_saida.drop(columns=[self.nome_coluna_saida], inplace=True)

        # ------------------------------------------------------------------
        # 8) INSERÇÃO da nova coluna na PRIMEIRA POSIÇÃO
        # ------------------------------------------------------------------
        # Usar .insert(0, ...) em vez de simplesmente atribuir (o que
        # colocaria a coluna no fim) tem uma razão prática: colocar
        # "tempo_dias" como primeira coluna torna o DataFrame mais legível
        # em análises visuais e destaca a variável independente das séries
        # temporais.
        #
        # O arredondamento para 8 casas decimais é uma quantização
        # deliberada: 10^(-8) dias ≈ 0,864 milissegundos, resolução mais
        # que suficiente para dados experimentais amostrados em segundos ou
        # frações de segundo, e reduz ruído de ponto flutuante nos últimos
        # dígitos.
        df_saida.insert(
            0,
            self.nome_coluna_saida,
            tempo_dias.round(8)
        )

        # ------------------------------------------------------------------
        # 9) RETORNO
        # ------------------------------------------------------------------
        # Retornamos o DataFrame já enriquecido. Note que o DataFrame
        # original permanece inalterado (graças à cópia feita no passo 2).
        return df_saida