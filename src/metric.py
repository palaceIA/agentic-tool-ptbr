import json
import re

from pydantic import BaseModel

class ParsedResponse(BaseModel) : 
    finished_thinking : bool = False
    attempted_call : bool = False
    valid : bool = False
    calls : list[dict] = []

class S5NanoMetric : 
    """Compara as respostas geradas com as esperadas (`chosen`).

    Em todos os exemplos:
    - decision_accuracy : acertou entre chamar ou não
    - finished_thinking : fechou o raciocínio

    Só nas respostas que tentaram chamar:
    - valid_json : chamadas bem formadas

    Só nos exemplos sem chamada:
    - false_call_rate : chamou quando não devia

    Só nos exemplos com chamada:
    - name_accuracy : função correta
    - arguments_accuracy : argumentos corretos
    - exact_match : função e argumentos corretos

    Métrica sem nenhum exemplo aplicável retorna NaN.
    """
    TOOL_CALL = re.compile(
        r"<tool_call>\s*(.*?)\s*</tool_call>" , 
        re.DOTALL
    )
    NAMES = (
        "decision_accuracy" , 
        "finished_thinking" , 
        "valid_json" , 
        "false_call_rate" , 
        "name_accuracy" , 
        "arguments_accuracy" , 
        "exact_match"
    )

    def compute(
        self , 
        predictions : list[str] , 
        references : list[str]
    ) -> dict[str , float] : 
        scores = {name : [] for name in self.NAMES}

        for prediction , reference in zip(
            predictions , 
            references , 
            strict=True
        ) : 
            result = self.score(
                self.parse(prediction) , 
                self.parse(reference)
            )
            for name , value in result.items() : 
                scores[name].append(value)

        return {
            name : self.mean(values) 
            for name , values in scores.items()
        }

    def score(
        self , 
        pred : ParsedResponse , 
        ref : ParsedResponse
    ) -> dict[str , bool] : 
        """Avalia um exemplo, só com as métricas que se aplicam."""
        same_decision = pred.attempted_call == ref.attempted_call
        result = {
            "finished_thinking" : pred.finished_thinking , 
            "decision_accuracy" : (
                pred.finished_thinking and same_decision
            )
        }
        if pred.attempted_call : 
            result["valid_json"] = pred.valid

        if not ref.attempted_call : 
            result["false_call_rate"] = pred.attempted_call
            return result

        name = self.same_calls(pred , ref , "name")
        arguments = self.same_calls(pred , ref , "arguments")
        result["name_accuracy"] = name
        result["arguments_accuracy"] = arguments
        result["exact_match"] = name and arguments
        return result

    def same_calls(
        self , 
        pred : ParsedResponse , 
        ref : ParsedResponse , 
        key : str
    ) -> bool : 
        if not pred.valid : 
            return False
        return self.same_value(
            [call[key] for call in pred.calls] , 
            [call[key] for call in ref.calls]
        )

    def parse(self , text : str) -> ParsedResponse : 
        """Só considera as chamadas feitas depois do </think>."""
        _ , closed , answer = text.rpartition("</think>")
        if not closed : 
            return ParsedResponse()

        opened = answer.count("<tool_call>")
        calls = [
            self.parse_call(block) 
            for block in self.TOOL_CALL.findall(answer)
        ]
        calls = [call for call in calls if call]
        return ParsedResponse(
            finished_thinking=True , 
            attempted_call=opened > 0 , 
            valid=len(calls) == opened , 
            calls=calls
        )

    @staticmethod
    def parse_call(block : str) -> dict | None : 
        try : 
            call = json.loads(block)
        except json.JSONDecodeError : 
            return None
        if not isinstance(call , dict) : 
            return None
        if not isinstance(call.get("name") , str) : 
            return None
        if not isinstance(call.get("arguments") , dict) : 
            return None
        return call

    @classmethod
    def same_value(cls , a , b) -> bool : 
        """Em JSON, 1 e 1.0 são iguais, mas True e 1 não."""
        if isinstance(a , bool) or isinstance(b , bool) : 
            return a is b
        if isinstance(a , str) and isinstance(b , str) : 
            return a.strip() == b.strip()
        if isinstance(a , dict) and isinstance(b , dict) : 
            return a.keys() == b.keys() and all(
                cls.same_value(a[key] , b[key]) 
                for key in a
            )
        if isinstance(a , list) and isinstance(b , list) : 
            return len(a) == len(b) and all(
                cls.same_value(x , y) 
                for x , y in zip(a , b)
            )
        return a == b

    @staticmethod
    def mean(values : list[bool]) -> float : 
        if not values : 
            return float("nan")
        return sum(values) / len(values)
