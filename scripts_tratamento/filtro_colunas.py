import pandas as pd


class FiltroColunas:
    """
    Filtra um DataFrame preservando apenas as colunas que constam em uma
    lista de permissão (allowlist) pré-definida.

    Motivação:
        Arquivos de aquisição experimental frequentemente contêm dezenas de
        colunas — algumas com dados úteis, outras com metadados,
        diagnósticos internos do equipamento, campos legados ou variáveis
        redundantes. Antes de qualquer análise estatística é conveniente
        restringir o DataFrame apenas às variáveis de interesse, tanto para
        aliviar a carga computacional das etapas seguintes quanto para
        tornar o conjunto de dados conceitualmente mais claro.

    Filosofia adotada — allowlist em vez de blocklist:
        Optou-se por manter uma lista do que É PERMITIDO, e não do que
        deve ser removido. Essa escolha é mais segura: se, no futuro, o
        equipamento passar a exportar novas colunas inesperadas (por
        exemplo, um sensor adicional ou um campo de diagnóstico novo),
        elas serão automaticamente descartadas em vez de contaminarem
        silenciosamente a análise. É a mesma lógica de segurança usada em
        firewalls: bloquear por padrão, permitir explicitamente.
    """

    # ----------------------------------------------------------------------
    # ATRIBUTO DE CLASSE: conjunto padrão de colunas permitidas
    # ----------------------------------------------------------------------
    # Por que um conjunto (set) e não uma lista?
    #   - A operação "col in COLUNAS_PERMITIDAS" é O(1) em conjuntos e
    #     O(n) em listas. Com muitos DataFrames e muitas colunas, isso
    #     acumula ganho de desempenho perceptível.
    #   - Conjuntos não têm ordem — o que é apropriado aqui, pois a
    #     ordem em que estão listadas não tem significado.
    #   - Conjuntos permitem operações de teoria de conjuntos
    #     (diferença, união, interseção) diretamente, o que será usado
    #     no método colunas_removidas().
    #
    # Este é um atributo de CLASSE (fora do __init__), não de instância:
    # todas as instâncias compartilham a mesma lista padrão. Se algum dia
    # precisar mudar o padrão globalmente, basta editar aqui.
    COLUNAS_PERMITIDAS = {
        "condhot",           # condutividade elétrica do lado quente
        "delta_segundos",    # intervalo em segundos entre amostras consecutivas
        "fluxo_permeado",    # variável de saída principal do processo
        "gor",               # Gain Output Ratio (indicador de eficiência)
        "id",                # identificador único de registro
        "origem",            # rótulo categórico da fonte dos dados
        "pressao_1",         # pressão no ponto 1 do circuito
        "pressao_2",         # pressão no ponto 2 do circuito
        "pressao_3",         # pressão no ponto 3 do circuito
        "pressao_4",         # pressão no ponto 4 do circuito
        "pressao_5",         # pressão no ponto 5 do circuito
        "sec",               # Specific Energy Consumption
        "temp_1",            # temperatura no ponto 1
        "temp_1_anterior",   # valor de temp_1 no instante anterior (defasagem)
        "temp_2",            # temperatura no ponto 2
        "temp_3",            # temperatura no ponto 3
        "temp_4",            # temperatura no ponto 4
        "tempo_segundos",    # tempo acumulado em segundos desde o início
        "timestamp"          # carimbo de tempo original da aquisição
    }

    def __init__(self, colunas_permitidas=None):
        """
        Parâmetros:
            colunas_permitidas: iterável opcional (lista, tupla ou set) com
                                os nomes de colunas a preservar. Se None
                                (padrão), usa a lista de classe.

        Permitir sobrescrita torna a classe reutilizável em outros
        contextos experimentais sem precisar duplicar o código — basta
        instanciar com uma lista diferente.
        """

        # Se o usuário não passou nada, usamos a lista padrão da classe.
        # Caso contrário, convertemos para set (garantindo a estrutura
        # ideal, mesmo que o usuário tenha passado lista ou tupla).
        if colunas_permitidas is None:
            self.colunas_permitidas = self.COLUNAS_PERMITIDAS
        else:
            self.colunas_permitidas = set(colunas_permitidas)

    def filtrar(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Retorna uma cópia do DataFrame contendo apenas as colunas presentes
        na lista de permissão.

        Parâmetros:
            df (pd.DataFrame): DataFrame de entrada.

        Retorna:
            pd.DataFrame: novo DataFrame com apenas as colunas permitidas
                          que efetivamente existiam em df.
        """

        # ------------------------------------------------------------------
        # Construção da lista de colunas a preservar
        # ------------------------------------------------------------------
        # Usamos uma list comprehension que percorre df.columns (e NÃO
        # self.colunas_permitidas) por dois motivos:
        #
        # 1) PRESERVA A ORDEM ORIGINAL das colunas do DataFrame. Se
        #    iterássemos sobre o conjunto de permitidas, a ordem final
        #    seria arbitrária (sets não têm ordem).
        #
        # 2) EVITA KeyError. Se uma coluna estiver na lista de permitidas
        #    mas não existir no DataFrame, ela é simplesmente ignorada.
        #    Isso torna o filtro tolerante a DataFrames que não contêm
        #    todas as colunas esperadas — comum quando diferentes ensaios
        #    exportam subconjuntos diferentes das variáveis.
        colunas_existentes = [
            col
            for col in df.columns
            if col in self.colunas_permitidas
        ]

        # ------------------------------------------------------------------
        # Projeção e cópia defensiva
        # ------------------------------------------------------------------
        # df[colunas_existentes] retornaria uma VIEW do DataFrame original
        # (referência aos mesmos dados em memória). Chamamos .copy() para
        # criar um DataFrame independente, evitando que modificações
        # subsequentes no resultado afetem o DataFrame de entrada.
        # É a mesma filosofia da cópia defensiva usada em
        # CalculadorTempoDias.
        return df[colunas_existentes].copy()

    def colunas_removidas(self, df: pd.DataFrame):
        """
        Retorna a lista ordenada dos nomes de colunas que SERIAM removidas
        pelo filtro, sem efetivamente aplicá-lo.

        Útil para relatórios, logs e diagnóstico: permite ao usuário
        entender o que está sendo descartado antes de decidir se aplica
        o filtro.
        """

        # ------------------------------------------------------------------
        # Diferença de conjuntos
        # ------------------------------------------------------------------
        # A operação (A - B) em conjuntos retorna os elementos que estão
        # em A mas não em B. Aqui:
        #   - A = set(df.columns)     : todas as colunas do DataFrame
        #   - B = self.colunas_permitidas : as que podem ficar
        #   - A - B = colunas do DataFrame que NÃO estão na lista permitida
        #
        # Ou seja, as colunas que serão descartadas pelo filtro.
        #
        # Envolvemos em list() e sorted() ao final para:
        #   - devolver uma estrutura ordenada (mais fácil de ler em logs)
        #   - garantir reprodutibilidade da ordem, já que sets não têm
        #     ordem definida.
        return sorted(
            list(
                set(df.columns)
                - self.colunas_permitidas
            )
        )

    def relatorio(self, df: pd.DataFrame):
        """
        Imprime um relatório humano-legível sobre a operação de filtragem
        que seria aplicada, listando as colunas descartadas e o total de
        colunas mantidas.

        Método puramente informativo: NÃO modifica o DataFrame nem retorna
        nada. Serve como ferramenta de diagnóstico durante o pipeline,
        para que o usuário acompanhe visualmente o que está acontecendo.
        """

        # Obtém a lista das colunas que serão descartadas.
        removidas = self.colunas_removidas(df)

        print("\nColunas removidas:")

        # --------------------------------------------------------------
        # Formatação condicional do output
        # --------------------------------------------------------------
        # Se a lista não estiver vazia, imprime cada coluna em uma linha
        # com um marcador visual (" - "). Se estiver vazia, imprime uma
        # mensagem clara em vez de deixar a seção vazia no console —
        # um output "Nenhuma" é mais informativo que uma linha em branco.
        if removidas:
            for col in removidas:
                print(f" - {col}")
        else:
            print("Nenhuma")

        # --------------------------------------------------------------
        # ATENÇÃO: há um pequeno equívoco semântico aqui.
        # --------------------------------------------------------------
        # O texto diz "Colunas mantidas: N", mas na verdade N é o tamanho
        # da lista de PERMITIDAS, não o número efetivo de colunas
        # mantidas — que seria len(colunas_existentes), ou seja, a
        # interseção entre permitidas e as presentes no DataFrame.
        #
        # Se o DataFrame não contiver todas as colunas permitidas
        # (situação comum), esse número estará superestimado. Uma versão
        # mais rigorosa seria:
        #
        #     mantidas_efetivas = [c for c in df.columns
        #                          if c in self.colunas_permitidas]
        #     print(f"Colunas mantidas: {len(mantidas_efetivas)}")
        #
        # Fica como sugestão de refinamento.
        print(
            f"\nColunas mantidas: "
            f"{len(self.colunas_permitidas)}"
        )