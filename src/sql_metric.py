from math import comb

class TextToSQLMetric : 
    """Resume os acertos com as mesmas contas do autor.

    - overall      : acerto geral
    - sql          : resultado da consulta igual ao do gabarito
    - sql_strict   : idem, com colunas, linhas e ordem idênticas
    - non_sql      : pediu esclarecimento ou recusou quando devia
    - agent_errors : conversas que terminaram sem resposta final
    """
    # Acerto geral publicado pelo autor no mesmo teste, em %
    REFERENCE = {
        "Qwen3-4B original (autor)" : 70.0 , 
        "Qwen3-4B treinado (autor)" : 75.0 , 
        "Qwen3.5-27B professor (autor)" : 82.0
    }

    def compute(self , rows : list[dict]) -> dict[str , float] : 
        def select(*types) -> list[dict] : 
            return [row for row in rows if row["type"] in types]

        return {
            "overall" : self.mean(rows , "correct") , 
            "sql" : self.mean(select("sql") , "correct") , 
            "sql_strict" : self.mean(select("sql") , "strict") , 
            "non_sql" : self.mean(
                select("clarification" , "unanswerable") , 
                "correct"
            ) , 
            "clarification" : self.mean(
                select("clarification") , 
                "correct"
            ) , 
            "unanswerable" : self.mean(
                select("unanswerable") , 
                "correct"
            ) , 
            "agent_errors" : self.mean(rows , "agent_error")
        }

    def compare(self , first : list[dict] , second : list[dict]) -> dict : 
        """Compara dois modelos nas perguntas que ambos responderam.

        `p_value` é o teste de McNemar exato: a chance de ver uma
        diferença deste tamanho se os modelos fossem iguais.
        """
        first = {row["id"] : row["correct"] for row in first}
        second = {row["id"] : row["correct"] for row in second}
        shared = sorted(first.keys() & second.keys())
        only_first = sum(
            first[key] and not second[key] for key in shared
        )
        only_second = sum(
            second[key] and not first[key] for key in shared
        )
        return {
            "questions" : len(shared) , 
            "first" : sum(first[key] for key in shared) , 
            "second" : sum(second[key] for key in shared) , 
            "only_first" : only_first , 
            "only_second" : only_second , 
            "p_value" : self.mcnemar(only_first , only_second)
        }

    @staticmethod
    def mcnemar(only_first : int , only_second : int) -> float : 
        total = only_first + only_second
        smaller = min(only_first , only_second)
        tail = sum(comb(total , k) for k in range(smaller + 1))
        return min(1.0 , 2 * tail / 2 ** total)

    @staticmethod
    def mean(rows : list[dict] , key : str) -> float | None : 
        if not rows : 
            return None
        return sum(bool(row[key]) for row in rows) / len(rows)
