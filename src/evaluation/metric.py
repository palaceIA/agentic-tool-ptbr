import ast
import json
import re

from pydantic import BaseModel

class ParsedResponse(BaseModel) : 
    finished_thinking : bool = False
    attempted_call : bool = False
    valid : bool = False
    calls : list[dict] = []

class Tucano2Metric : 
    """Compara as respostas geradas com as esperadas (`chosen`).

    Em todos os exemplos:
    - decision_accuracy : acertou entre chamar ou não
    - finished_thinking : não deixou o raciocínio aberto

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
                self.parse_reference(reference)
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
        """Ignora o raciocínio; se ele não foi fechado, não há resposta."""
        _ , closed , answer = text.rpartition("</think>")
        if not closed and "<think>" in text : 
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

    def parse_reference(self , text : str) -> ParsedResponse : 
        return self.parse(text)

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

class Tucano2BenchmarkMetric(Tucano2Metric) : 
    """Corrige as respostas com as regras do BFCL.

    Cada argumento pode ter mais de um valor aceito, a ordem das chamadas
    não importa e textos ignoram maiúsculas, espaços e pontuação.

    Além das métricas de `Tucano2Metric`, só nos exemplos com chamada:
    - count_accuracy : número certo de chamadas
    - name_accuracy : funções corretas
    - exact_match : todas as chamadas corretas
    """
    FUNCTION = re.compile(
        r"<function=([^>]+)>(.*?)</function>" , 
        re.DOTALL
    )
    PARAMETER = re.compile(
        r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>" , 
        re.DOTALL
    )
    IGNORED = re.compile(r"[ ,./\-_*^]")
    NAMES = (
        "decision_accuracy" , 
        "finished_thinking" , 
        "valid_call" , 
        "false_call_rate" , 
        "count_accuracy" , 
        "name_accuracy" , 
        "exact_match"
    )

    def parse_reference(self , text : str) -> list[dict] : 
        return json.loads(text)

    def parse_call(self , block : str) -> dict | None : 
        """Lê chamadas em JSON (formato do Tucano2) ou em XML."""
        if block.startswith("{") : 
            return super().parse_call(block)
        function = self.FUNCTION.search(block)
        if not function : 
            return None
        name , body = function.groups()
        parameters = self.PARAMETER.findall(body)
        if len(parameters) != body.count("<parameter=") : 
            return None
        return {"name" : name.strip() , "arguments" : dict(parameters)}

    def score(
        self , 
        pred : ParsedResponse , 
        ref : list[dict]
    ) -> dict[str , bool] : 
        same_decision = pred.attempted_call == bool(ref)
        result = {
            "finished_thinking" : pred.finished_thinking , 
            "decision_accuracy" : (
                pred.finished_thinking and same_decision
            )
        }
        if pred.attempted_call : 
            result["valid_call"] = pred.valid

        if not ref : 
            result["false_call_rate"] = pred.attempted_call
            return result

        calls = pred.calls if pred.valid else []
        names = [call["name"] for call in calls]
        expected = [name for answer in ref for name in answer]
        result["count_accuracy"] = len(calls) == len(ref)
        result["name_accuracy"] = sorted(names) == sorted(expected)
        result["exact_match"] = self.match(calls , ref)
        return result

    def match(self , calls : list[dict] , answers : list[dict]) -> bool : 
        """Associa cada chamada a uma resposta, em qualquer ordem."""
        if len(calls) != len(answers) : 
            return False
        if not calls : 
            return True
        return any(
            self.same_call(calls[0] , answer)
            and self.match(calls[1:] , answers[:i] + answers[i + 1:])
            for i , answer in enumerate(answers)
        )

    def same_call(self , call : dict , answer : dict) -> bool : 
        name , options = next(iter(answer.items()))
        return call["name"] == name and self.same_object(
            call["arguments"] , 
            options
        )

    def same_object(self , value : dict , options : dict) -> bool : 
        """`options` traz os valores aceitos; "" marca campo opcional."""
        if any(key not in options for key in value) : 
            return False
        # um exemplo do BFCL traz o valor solto, fora de uma lista
        options = {
            key : accepted if isinstance(accepted , list) else [accepted]
            for key , accepted in options.items()
        }
        return all(
            any(self.same_option(value[key] , item) for item in accepted)
            if key in value else "" in accepted
            for key , accepted in options.items()
        )

    def same_option(self , value , option) -> bool : 
        if isinstance(option , str) : 
            return self.normalize(value) == self.normalize(option)
        # no XML todo valor chega como texto
        if isinstance(value , str) : 
            value = self.to_value(value)
        if isinstance(option , dict) : 
            return isinstance(value , dict) and self.same_object(
                value , 
                option
            )
        if isinstance(option , list) : 
            return (
                isinstance(value , list)
                and len(value) == len(option)
                and all(map(self.same_option , value , option))
            )
        return self.same_value(value , option)

    def normalize(self , value) -> str : 
        text = self.IGNORED.sub("" , str(value))
        return text.lower().replace("'" , '"')

    @staticmethod
    def to_value(text : str) : 
        for convert in (json.loads , ast.literal_eval) : 
            try : 
                return convert(text)
            except (ValueError , SyntaxError) : 
                continue
        return text
