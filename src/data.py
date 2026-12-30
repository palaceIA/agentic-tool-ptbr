import json

from pathlib import Path

from datasets import (
    ClassLabel , 
    Dataset , 
    DatasetDict , 
    load_dataset
)

from src.settings import Config

class S5NanoData : 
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
        files = sorted(
            str(file) 
            for file in self.config.path.rglob("*.parquet")
        )
        if not files : 
            raise FileNotFoundError(
                f"Nenhum .parquet em '{self.config.path}'. "
                "Rode ./download.sh antes."
            )
        dataset = load_dataset(
            "parquet" , 
            data_files=files , 
            split="train"
        )
        dataset = dataset.map(
            self.to_sft , 
            remove_columns=dataset.column_names
        )
        self.dataset = dataset.cast_column(
            "has_tool_call" , 
            ClassLabel(names=["no" , "yes"])
        )

    def split_dataset(self) -> None : 
        split = self.config.split
        holdout = split.val + split.test

        train , rest = self.stratified_split(
            self.dataset , 
            holdout
        )
        val , test = self.stratified_split(
            rest , 
            split.test / holdout
        )
        self.splits = DatasetDict({
            "train" : train , 
            "val" : val , 
            "test" : test
        })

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

    @staticmethod
    def to_sft(example : dict) -> dict : 
        """Usa só a resposta `chosen`, com o raciocínio em <think>."""
        response = example["chosen"][-1]["content"]
        answer = response.split("</think>")[-1]
        return {
            "id" : example["id"] , 
            "prompt" : example["prompt"] , 
            "completion" : example["chosen"] , 
            "has_tool_call" : int("<tool_call>" in answer)
        }

    @staticmethod
    def reference(example : dict) -> str : 
        return example["completion"][-1]["content"]

    @staticmethod
    def tools(example : dict) -> None : 
        """As ferramentas já estão no texto do prompt."""
        return None

class S5NanoBenchmarkData : 
    """BFCL em português: um split por categoria do config.

    Ferramentas e gabarito ficam em JSON, porque cada exemplo tem um
    esquema diferente e o Arrow misturaria os campos.
    """
    TYPES = {
        "dict" : "object" , 
        "float" : "number" , 
        "tuple" : "array" , 
        "any" : "string"
    }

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
        path = self.config.path / name
        if not path.exists() : 
            raise FileNotFoundError(
                f"'{path}' não existe. Rode ./download.sh antes."
            )
        answers = {}
        # nas categorias irrelevance o certo é não chamar: não há gabarito
        if "irrelevance" not in category : 
            answers = {
                row["id"] : row["ground_truth"]
                for row in self.read(
                    self.config.path / "possible_answer" / name
                )
            }
        return Dataset.from_list([
            {
                "id" : row["id"] , 
                "prompt" : row["question"][0] , 
                "tools" : json.dumps(
                    [self.to_tool(item) for item in row["function"]] , 
                    ensure_ascii=False
                ) , 
                "reference" : json.dumps(
                    answers[row["id"]] if answers else [] , 
                    ensure_ascii=False
                )
            }
            for row in self.read(path)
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

    def to_tool(self , function : dict) -> dict : 
        return {
            "type" : "function" , 
            "function" : self.convert_types(function)
        }

    def convert_types(self , schema) : 
        """Troca os tipos do BFCL (dict, float) pelos do JSON Schema."""
        if isinstance(schema , list) : 
            return [self.convert_types(item) for item in schema]
        if not isinstance(schema , dict) : 
            return schema
        return {
            key : (
                self.TYPES.get(value , value)
                if key == "type" and isinstance(value , str)
                else self.convert_types(value)
            )
            for key , value in schema.items()
        }

    @staticmethod
    def read(path : Path) -> list[dict] : 
        with open(path , encoding="utf-8") as file : 
            return [json.loads(line) for line in file if line.strip()]

    @staticmethod
    def reference(example : dict) -> str : 
        return example["reference"]

    @staticmethod
    def tools(example : dict) -> list[dict] : 
        return json.loads(example["tools"])
