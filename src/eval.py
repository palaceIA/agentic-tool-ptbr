import json
import math

from pathlib import Path

import torch

from datasets import Dataset
from tqdm.auto import tqdm

from src.data import S5NanoData
from src.metric import S5NanoMetric
from src.model import Device , S5NanoModel
from src.settings import Config

class S5NanoEval : 
    """Avalia o modelo original ou um adapter LoRA nos exemplos.

    O modelo é carregado uma vez; `run` pode ser chamado várias vezes.
    Cada resposta é salva na hora em `predictions.jsonl`, e um novo
    `run` continua de onde parou. Se o adapter foi treinado de novo na
    mesma pasta, use `resume=False` para descartar as respostas antigas.
    """
    def __init__(
        self , 
        config : Config , 
        adapter : str | None = None , 
        output_dir : str = "results" , 
        max_new_tokens : int = 2048 , 
        require_gpu : bool = True
    ):
        self.config = config
        self.adapter = adapter
        self.max_new_tokens = max_new_tokens
        self.name = Path(adapter).name if adapter else "base"
        self.output_dir = Path(output_dir) / self.name
        self.metric = S5NanoMetric()
        self.data = None
        self.model = None
        self.rows = []
        self.metrics = {}

        if require_gpu : 
            self.check_gpu()
        self.load()

    @staticmethod
    def check_gpu() -> None : 
        if not torch.cuda.is_available() : 
            raise RuntimeError(
                "Nenhuma GPU CUDA encontrada. No VS Code, escolha "
                "Select Kernel > Colab e um servidor com GPU."
            )
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    def load(self) -> None : 
        self.data = S5NanoData(self.config)
        self.model = S5NanoModel(
            adapter=self.adapter , 
            config=self.config , 
            device=Device()
        )

    def run(
        self , 
        size : int = 200 , 
        split : str = "test" , 
        resume : bool = True
    ) -> dict[str , float] : 
        dataset = self.data.sample(split , size)
        folder = self.output_dir / f"{split}_{len(dataset)}"
        folder.mkdir(parents=True , exist_ok=True)

        self.generate(
            dataset , 
            folder / "predictions.jsonl" , 
            resume
        )
        self.metrics = self.metric.compute(
            [row["prediction"] for row in self.rows] , 
            [row["reference"] for row in self.rows]
        )
        self.save_metrics(folder / "metrics.json")
        self.report(folder)
        return self.metrics

    def generate(
        self , 
        dataset : Dataset , 
        path : Path , 
        resume : bool
    ) -> None : 
        ids = set(dataset["id"])
        self.rows = [
            row for row in self.read(path , resume)
            if row["id"] in ids
        ]
        done = {row["id"] for row in self.rows}
        if done : 
            print(f"Retomando: {len(done)} de {len(ids)} já prontos")

        with open(path , "w" , encoding="utf-8") as file : 
            for row in self.rows : 
                self.write(file , row)

            for example in tqdm(dataset , desc="Avaliando") : 
                if example["id"] in done : 
                    continue
                row = self.predict(example)
                self.rows.append(row)
                self.write(file , row)

    def predict(self , example : dict) -> dict : 
        reference = example["completion"][-1]["content"]
        prediction = self.model.generate(
            example["prompt"] , 
            max_new_tokens=self.max_new_tokens
        )
        return {
            "id" : example["id"] , 
            "max_new_tokens" : self.max_new_tokens , 
            "prompt" : example["prompt"][-1]["content"] , 
            "reference" : reference , 
            "prediction" : prediction , 
            "scores" : self.metric.score(
                self.metric.parse(prediction) , 
                self.metric.parse(reference)
            )
        }

    def read(self , path : Path , resume : bool) -> list[dict] : 
        """Lê as respostas salvas com o mesmo limite de tokens."""
        if not resume or not path.exists() : 
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").split("\n") : 
            try : 
                row = json.loads(line)
            except json.JSONDecodeError : 
                continue  # linha vazia ou cortada por uma queda
            if row["max_new_tokens"] == self.max_new_tokens : 
                rows.append(row)
        return rows

    @staticmethod
    def write(file , row : dict) -> None : 
        file.write(json.dumps(row , ensure_ascii=False) + "\n")
        file.flush()

    def errors(self) -> list[dict] : 
        """Exemplos em que a decisão ou a chamada saiu errada."""
        return [
            row for row in self.rows
            if not row["scores"].get(
                "exact_match" , 
                row["scores"]["decision_accuracy"]
            )
        ]

    def save_metrics(self , path : Path) -> None : 
        summary = {
            "adapter" : self.adapter , 
            "size" : len(self.rows) , 
            "max_new_tokens" : self.max_new_tokens , 
            "metrics" : {
                name : None if math.isnan(value) else value
                for name , value in self.metrics.items()
            }
        }
        path.write_text(
            json.dumps(summary , indent=2 , ensure_ascii=False) , 
            encoding="utf-8"
        )

    def report(self , folder : Path) -> None : 
        print(f"\n{self.name} | {len(self.rows)} exemplos")
        for name , value in self.metrics.items() : 
            text = "n/a" if math.isnan(value) else f"{value:.2%}"
            print(f"{name:<20} {text:>8}")
        print(f"Erros: {len(self.errors())} | Salvo em: {folder}")
