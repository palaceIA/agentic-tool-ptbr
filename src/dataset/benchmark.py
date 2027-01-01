import json

from datasets import (
    Dataset , 
    DatasetDict
)

from src.dataset.tool_schema import read_jsonl , ToolSchema
from src.settings import Config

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
