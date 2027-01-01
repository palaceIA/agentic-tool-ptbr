import json
import random
import re

from datasets import (
    ClassLabel , 
    Dataset , 
    DatasetDict
)

from src.dataset.tool_schema import read_jsonl , ToolSchema
from src.settings import Config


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