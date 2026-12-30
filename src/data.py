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
