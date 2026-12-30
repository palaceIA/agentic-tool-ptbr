import torch 

from pydantic import BaseModel
from transformers import (
    AutoTokenizer , 
    AutoModelForCausalLM , 
    BitsAndBytesConfig
) 
from peft import PeftModel

from src.settings import CONFIG , Config

class Device(BaseModel) : 
    @staticmethod
    def get_device() -> tuple[torch.device , torch.dtype] : 
        if torch.cuda.is_available() :
            has_bf16 = torch.cuda.is_bf16_supported(
                including_emulation=False
            ) 
            dtype = (
                torch.bfloat16 
                if has_bf16 else torch.float16
            ) 
            return (
                torch.device(CONFIG.experiment.device) , 
                dtype
            )
        return (
            torch.device(CONFIG.experiment.fallback_device) , 
            torch.float32
        )
        
class S5NanoModel : 
    def __init__(
        self,
        adapter : str | None , 
        config : Config , 
        device : Device
    ):
        self.config = config
        self.device = device 
        self.adapter = adapter
        self.tokenizer = None
        self.model = None
        
        self.load_tokenizer()
        self.load_model()
        
    def load_tokenizer(self) -> None : 
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.experiment.model.path
        )
        if tokenizer.pad_token_id is None : 
            tokenizer.pad_token_id = tokenizer.eos_token_id 
        self.tokenizer = tokenizer
    
    def load_model(self) -> None : 
        device , dtype = self.device.get_device()
        quantization_config = None
        if device.type == "cuda" : 
            quantization_config = BitsAndBytesConfig(
                **self.config.experiment.bitsandbytes.model_dump() , 
                bnb_4bit_compute_dtype=dtype
            )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.experiment.model.path , 
            dtype=dtype , 
            quantization_config=quantization_config , 
            device_map={"" : device}
        )
        if self.adapter : 
            model = PeftModel.from_pretrained(model,self.adapter)
        
        model.generation_config.temperature = None 
        model.generation_config.top_p = None 
        
        self.model = model.eval()
        
    def build_prompt(
        self , 
        messages : str | list[dict] , 
        tools : list[dict] | None = None , 
        enable_thinking : bool = True
    ) -> str : 
        if isinstance(messages , str) : 
            messages = [{"role" : "user" , "content" : messages}]
        return self.tokenizer.apply_chat_template(
            messages , 
            tools=tools , 
            tokenize=False , 
            add_generation_prompt=True , 
            enable_thinking=enable_thinking
        )
    
    def generate(
        self , 
        messages : str | list[dict] , 
        tools : list[dict] | None = None , 
        enable_thinking : bool = True , 
        max_new_tokens : int = 2048
    ) -> str : 
        """Gera uma resposta (greedy) e retorna somente o texto novo.

        Com `enable_thinking=True` o prompt já termina em `<think>`, então a
        resposta começa no raciocínio e só contém o `</think>` de fechamento.
        """
        return self.generate_batch(
            [messages] , 
            [tools] , 
            enable_thinking , 
            max_new_tokens
        )[0]
    
    @torch.inference_mode()
    def generate_batch(
        self , 
        batch : list[str | list[dict]] , 
        tools : list[list[dict] | None] | None = None , 
        enable_thinking : bool = True , 
        max_new_tokens : int = 2048
    ) -> list[str] : 
        """Gera várias respostas ao mesmo tempo, na ordem do lote.

        `tools` tem uma lista de ferramentas para cada item do lote.
        """
        tools = tools or [None] * len(batch)
        prompts = [
            self.build_prompt(messages , functions , enable_thinking)
            for messages , functions in zip(batch , tools , strict=True)
        ]
        # padding à esquerda: toda resposta começa na mesma posição
        inputs = self.tokenizer(
            prompts , 
            return_tensors="pt" , 
            add_special_tokens=False , 
            padding=True , 
            padding_side="left"
        ).to(self.model.device)
        output = self.model.generate(
            **inputs , 
            max_new_tokens=max_new_tokens , 
            do_sample=False , 
            pad_token_id=self.tokenizer.pad_token_id
        )
        new_tokens = output[: , inputs["input_ids"].shape[1]:]
        texts = self.tokenizer.batch_decode(
            new_tokens , 
            skip_special_tokens=True
        )
        return [text.strip() for text in texts]
