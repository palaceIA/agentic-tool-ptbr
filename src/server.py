import os
import subprocess
import time
import urllib.error
import urllib.request

from pathlib import Path

import yaml

from huggingface_hub import hf_hub_download

from src.settings import Config

class ModelServer : 
    """Serve um modelo GGUF com o llama-server.

    `models_yaml` diz ao agente do autor onde encontrar o modelo.
    Só um modelo fica na GPU por vez: `start` encerra o anterior.
    """
    ALIAS = "text2sql"
    PORT = 18080  # a 8080 já é usada pelo Colab

    def __init__(self , config : Config , require_gpu : bool = True):
        self.config = config.experiment.text_to_sql
        self.seed = config.experiment.seed
        self.require_gpu = require_gpu
        self.binary = self.config.server.binary.resolve()
        self.log_path = Path("llama-server.log").resolve()
        self.url = f"http://127.0.0.1:{self.PORT}"
        self.process = None
        self.model = None

    def start(self , model : str , timeout : int = 300) -> None : 
        if self.model == model and self.healthy() : 
            return
        self.stop()
        if self.healthy() : 
            raise RuntimeError(
                f"Já existe outro servidor em {self.url}. "
                "Encerre-o antes de continuar."
            )
        if self.require_gpu : 
            self.check_gpu()

        path = self.download(model)
        with open(self.log_path , "w" , encoding="utf-8") as log : 
            self.process = subprocess.Popen(
                self.command(path) , 
                env=self.environment() , 
                stdout=log , 
                stderr=subprocess.STDOUT
            )
        self.model = model
        self.wait(timeout)
        print(f"Servindo {model} em {self.url}")

    def models_yaml(self) -> str : 
        model = {
            "provider" : "openai" , 
            "model_name" : self.ALIAS , 
            "api_key" : "local" , 
            "base_url" : f"{self.url}/v1" , 
            "tool_choice" : "auto"
        }
        return yaml.safe_dump({"models" : [model]} , sort_keys=False)

    def download(self , model : str) -> str : 
        if model not in self.config.models : 
            raise ValueError(
                f"Modelo {model} não está no config.yaml. "
                f"Opções: {list(self.config.models)}"
            )
        gguf = self.config.models[model]
        return hf_hub_download(gguf.repository , gguf.file)

    def command(self , path : str) -> list[str] : 
        server = self.config.server
        options = {
            "--model" : path , 
            "--alias" : self.ALIAS , 
            "--host" : "127.0.0.1" , 
            "--port" : self.PORT , 
            # O contexto total é dividido entre as conversas
            "--ctx-size" : server.context * server.parallel , 
            "--parallel" : server.parallel , 
            "--n-gpu-layers" : "all" if self.require_gpu else "auto" , 
            "--temp" : server.temperature , 
            "--top-p" : server.top_p , 
            "--top-k" : server.top_k , 
            "--min-p" : server.min_p , 
            "--seed" : self.seed , 
            # Não acrescenta instruções ao prompt do autor
            "--prompt-hints" : "off"
        }
        command = [str(self.binary) , "--jinja" , "--no-kv-unified"]
        for name , value in options.items() : 
            command += [name , str(value)]
        return command

    def environment(self) -> dict[str , str] : 
        """Acrescenta as bibliotecas CUDA que vêm com o llama.cpp."""
        paths = [
            str(self.binary.parent) , 
            os.environ.get("LD_LIBRARY_PATH" , "")
        ]
        return {
            **os.environ , 
            "LD_LIBRARY_PATH" : ":".join(filter(None , paths))
        }

    def check_gpu(self) -> None : 
        result = subprocess.run(
            [str(self.binary) , "--list-devices"] , 
            env=self.environment() , 
            capture_output=True , 
            text=True
        )
        if "CUDA0" not in result.stdout + result.stderr : 
            raise RuntimeError(
                "O llama.cpp não encontrou a GPU:\n"
                + result.stdout + result.stderr
            )

    def healthy(self) -> bool : 
        try : 
            url = f"{self.url}/health"
            with urllib.request.urlopen(url , timeout=10) as response : 
                return response.status == 200
        except (urllib.error.URLError , OSError) : 
            return False

    def wait(self , timeout : int) -> None : 
        """Espera o modelo carregar; se falhar, mostra o log."""
        limit = time.time() + timeout
        while time.time() < limit : 
            if self.process.poll() is not None : 
                break
            if self.healthy() : 
                return
            time.sleep(1)
        self.stop()
        log = self.log_path.read_text(
            encoding="utf-8" , 
            errors="replace"
        )
        raise RuntimeError(f"O servidor não subiu:\n{log[-3000 : ]}")

    def stop(self) -> None : 
        if self.process is not None : 
            self.process.terminate()
            try : 
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired : 
                self.process.kill()
                self.process.wait()
        self.process = None
        self.model = None
