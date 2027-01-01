import json
import random
import re

from pathlib import Path

from datasets import (
    ClassLabel , 
    Dataset , 
    DatasetDict
)

from src.settings import Config

def read_jsonl(path : Path) -> list[dict] : 
    if not path.exists() : 
        raise FileNotFoundError(
            f"'{path}' não existe. Rode ./download.sh antes."
        )
    with open(path , encoding="utf-8") as file : 
        return [json.loads(line) for line in file if line.strip()]

class ToolSchema : 
    """Converte as ferramentas de cada fonte para o JSON Schema."""
    TYPES = {
        "str" : "string" , 
        "int" : "integer" , 
        "float" : "number" , 
        "bool" : "boolean" , 
        "dict" : "object" , 
        "list" : "array" , 
        "tuple" : "array" , 
        "set" : "array" , 
        "callable" : "string" , 
        "any" : "string"
    }

    @classmethod
    def to_tool(cls , item : dict) -> dict : 
        function = item.get("function" , item)
        parameters = function.get("parameters") or {}
        if isinstance(parameters.get("type") , str) : 
            schema = dict(parameters)
            # o when2call guarda `required` fora de `parameters`
            if function.get("required") and not schema.get("required") : 
                schema["required"] = function["required"]
        else : 
            # o xlam lista os parâmetros direto, sem o esquema em volta
            schema = {
                "type" : "object" , 
                "properties" : parameters , 
                "required" : [
                    name for name , value in parameters.items()
                    if cls.is_required(value)
                ]
            }
        return {
            "type" : "function" , 
            "function" : {
                "name" : function["name"] , 
                "description" : function.get("description") or "" , 
                "parameters" : cls.convert_types(schema)
            }
        }

    @staticmethod
    def is_required(parameter : dict) -> bool : 
        kind = parameter.get("type" , "")
        return not (
            "default" in parameter 
            or "optional" in kind 
            or "default" in kind
        )

    @classmethod
    def convert_types(cls , schema) : 
        """Troca os tipos do Python ("List[int]" , "str, optional")."""
        if isinstance(schema , list) : 
            return [cls.convert_types(item) for item in schema]
        if not isinstance(schema , dict) : 
            return schema
        return {
            key : (
                cls.convert_type(value)
                if key == "type" and isinstance(value , str)
                else cls.convert_types(value)
            )
            for key , value in schema.items()
        }

    @classmethod
    def convert_type(cls , kind : str) -> str : 
        name = re.match(r"\w*" , kind).group().lower()
        return cls.TYPES.get(name , name or "string")

class Tucano2Data : 
    """Dados de treino: a primeira resposta de cada conversa.

    As chamadas viram texto no formato do Tucano2, em <tool_call>.
    """
    def __init__(
        self , 
        config : Config
    ):
        self.config = config.experiment.dataset
        self.seed = config.experiment.seed
        self.dataset = None
        self.splits = None

        self.load_dataset()
        self.split_dataset()

    def load_dataset(self) -> None : 
        rows = []
        for source , limit in self.config.sources.items() : 
            items = read_jsonl(
                self.config.path / "data" / f"{source}.jsonl"
            )
            if limit is not None and limit < len(items) : 
                items = random.Random(self.seed).sample(items , limit)
            rows.extend(self.to_sft(item) for item in items)
        self.dataset = Dataset.from_list(rows).cast_column(
            "has_tool_call" , 
            ClassLabel(names=["no" , "yes"])
        )

    def split_dataset(self) -> None : 
        """Divide por pergunta: as repetidas ficam no mesmo split."""
        questions = [
            self.normalize(prompt[-1]["content"])
            for prompt in self.dataset["prompt"]
        ]
        labels = dict(zip(questions , self.dataset["has_tool_call"]))
        groups = Dataset.from_dict({
            "question" : list(labels) , 
            "has_tool_call" : list(labels.values())
        }).cast_column(
            "has_tool_call" , 
            self.dataset.features["has_tool_call"]
        )

        split = self.config.split
        holdout = split.val + split.test
        train , rest = self.stratified_split(groups , holdout)
        val , test = self.stratified_split(rest , split.test / holdout)

        self.splits = DatasetDict({
            name : self.select(questions , set(group["question"]))
            for name , group in (
                ("train" , train) , 
                ("val" , val) , 
                ("test" , test)
            )
        })

    def select(self , questions : list[str] , chosen : set[str]) -> Dataset : 
        return self.dataset.select([
            i for i , question in enumerate(questions)
            if question in chosen
        ])

    @staticmethod
    def normalize(text : str) -> str : 
        return re.sub(r"\W+" , " " , text).strip().lower()

    def sample(
        self , 
        split : str = "val" , 
        size : int | None = None
    ) -> Dataset : 
        """Amostra de um split, com a mesma proporção de chamadas."""
        dataset = self.splits[split]
        size = size or self.config.eval_samples
        if size >= len(dataset) : 
            return dataset
        _ , sample = self.stratified_split(dataset , size)
        return sample

    def stratified_split(
        self , 
        dataset : Dataset , 
        test_size : float | int
    ) -> tuple[Dataset , Dataset] : 
        parts = dataset.train_test_split(
            test_size=test_size , 
            seed=self.seed , 
            stratify_by_column="has_tool_call"
        )
        return parts["train"] , parts["test"]

    @classmethod
    def to_sft(cls , example : dict) -> dict : 
        messages = example["messages"]
        first = next(
            i for i , message in enumerate(messages)
            if message["role"] == "assistant"
        )
        answer = messages[first]
        return {
            "id" : f"{example['source']}-{example['id']}" , 
            "prompt" : [
                {"role" : item["role"] , "content" : item["content"]}
                for item in messages[:first]
            ] , 
            "completion" : [{
                "role" : "assistant" , 
                "content" : cls.to_text(answer)
            }] , 
            "tools" : json.dumps(
                [
                    ToolSchema.to_tool(item) 
                    for item in json.loads(example["tools"])
                ] , 
                ensure_ascii=False
            ) , 
            "has_tool_call" : int(bool(answer["tool_calls"]))
        }

    @staticmethod
    def to_text(answer : dict) -> str : 
        parts = [answer["content"]] if answer["content"] else []
        for item in answer["tool_calls"] or [] : 
            call = json.dumps(
                {
                    "name" : item["function"]["name"] , 
                    "arguments" : json.loads(item["function"]["arguments"])
                } , 
                ensure_ascii=False
            )
            parts.append(f"<tool_call>\n{call}\n</tool_call>")
        return "\n".join(parts)

    @staticmethod
    def reference(example : dict) -> str : 
        return example["completion"][-1]["content"]

    @staticmethod
    def tools(example : dict) -> list[dict] : 
        return json.loads(example["tools"])

class Tucano2BenchmarkData : 
    """BFCL em português: um split por categoria do config.

    Ferramentas e gabarito ficam em JSON, porque cada exemplo tem um
    esquema diferente e o Arrow misturaria os campos.
    """
    def __init__(
        self , 
        config : Config
    ):
        self.config = config.experiment.benchmark
        self.seed = config.experiment.seed
        self.splits = None

        self.load_dataset()

    def load_dataset(self) -> None : 
        self.splits = DatasetDict({
            category : self.load_category(category)
            for category in self.config.categories
        })

    def load_category(self , category : str) -> Dataset : 
        name = f"BFCL_v3_{category}.json"
        rows = read_jsonl(self.config.path / name)

        # nas categorias irrelevance o certo é não chamar: não há gabarito
        answers = {row["id"] : [] for row in rows}
        if "irrelevance" not in category : 
            answers = {
                row["id"] : row["ground_truth"]
                for row in read_jsonl(
                    self.config.path / "possible_answer" / name
                )
            }
        missing = [row["id"] for row in rows if row["id"] not in answers]
        if missing : 
            print(f"{category}: sem gabarito, ignorados: {missing}")

        return Dataset.from_list([
            {
                "id" : row["id"] , 
                "prompt" : row["question"][0] , 
                "tools" : json.dumps(
                    [ToolSchema.to_tool(item) for item in row["function"]] , 
                    ensure_ascii=False
                ) , 
                "reference" : json.dumps(
                    answers[row["id"]] , 
                    ensure_ascii=False
                )
            }
            for row in rows if row["id"] in answers
        ])

    def sample(
        self , 
        split : str , 
        size : int | None = None
    ) -> Dataset : 
        dataset = self.splits[split]
        if size is None or size >= len(dataset) : 
            return dataset
        return dataset.shuffle(seed=self.seed).select(range(size))

    @staticmethod
    def reference(example : dict) -> str : 
        return example["reference"]

    @staticmethod
    def tools(example : dict) -> list[dict] : 
        return json.loads(example["tools"])
