import yaml 

from pathlib import Path 
from typing import Literal 
from pydantic import (
    BaseModel , 
    ConfigDict , 
    model_validator
) 

class BaseConfig(BaseModel) : 
    model_config = ConfigDict(extra="forbid")
    
class ModelConfig(BaseConfig) : 
    repository : str 
    path : str 
    
class DatasetSplitConfig(BaseConfig):
    train: float = 0.8
    val: float = 0.1
    test: float = 0.1
    @model_validator(mode="after")
    
    def validate_split(self):
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Dataset splits must sum to 1.0, got {total}"
            )
        return self

class DatasetConfig(BaseConfig):
    repository: str
    subset: str
    path: Path
    eval_samples: int = 500
    split: DatasetSplitConfig

class BenchmarkConfig(BaseConfig):
    repository: str
    path: Path
    categories: list[str]

class ServerConfig(BaseConfig):
    binary: Path
    context: int = 37000
    parallel: int = 2
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.05

class GGUFConfig(BaseConfig):
    repository: str
    file: str

class TextToSQLConfig(BaseConfig):
    agent_path: Path
    database: str
    max_iterations: int = 25
    results: Path
    server: ServerConfig
    models: dict[str, GGUFConfig]

class BitsAndBytesConfig(BaseConfig):
    load_in_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True

class LoraConfig(BaseConfig):
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type : str =  "CAUSAL_LM"
    target_modules: list[str]

class SFTConfig(BaseConfig):
    output_dir: str
    max_length: int = 2048
    learning_rate: float = 1e-4
    num_train_epochs: int = 2
    lr_scheduler_type: str = "cosine"
    warmup_steps: int = 35
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    eval_strategy: Literal["no", "steps", "epoch"] = "steps"
    eval_steps: int = 500
    save_strategy: Literal["no", "steps", "epoch", "best"] = "steps"
    save_steps: int = 500
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    report_to: str = "tensorboard"

class ExperimentConfig(BaseConfig):
    seed: int = 42
    device : str = "cuda"
    fallback_device : str = "cpu" 
    model: ModelConfig
    dataset: DatasetConfig
    benchmark: BenchmarkConfig
    text_to_sql: TextToSQLConfig
    bitsandbytes: BitsAndBytesConfig
    lora: LoraConfig
    sft: SFTConfig

class Config(BaseConfig):
    experiment: ExperimentConfig
    @classmethod
    def from_yaml(cls, path: str | Path):
        with open(path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
        return cls.model_validate(data)
    
CONFIG = Config.from_yaml("config.yaml")