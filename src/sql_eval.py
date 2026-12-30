import importlib
import json
import shutil
import sys
import time

from concurrent.futures import ThreadPoolExecutor , as_completed
from pathlib import Path

from tqdm.auto import tqdm

from src.server import ModelServer
from src.settings import Config
from src.sql_metric import TextToSQLMetric

class TextToSQLEval : 
    """Avalia modelos com o agente e o corretor do autor.

    Do código dele, só muda o endereço do modelo em `models.yaml`.

    Cada resposta é salva na hora em `predictions.jsonl`, e um novo
    `run` continua de onde parou, mesmo com outro `size`. A conversa
    inteira fica em `conversations/`. Use `round_id` para repetir a
    avaliação e medir quanto o resultado varia.
    """
    def __init__(
        self , 
        config : Config , 
        output_dir : str | None = None , 
        require_gpu : bool = True
    ):
        self.config = config.experiment.text_to_sql
        self.output_dir = Path(output_dir or self.config.results)
        self.metric = TextToSQLMetric()
        self.server = ModelServer(config , require_gpu=require_gpu)
        self.runner = None
        self.questions = []
        self.load()

    def load(self) -> None : 
        """Importa a avaliação do autor e lê as perguntas."""
        path = self.config.agent_path.resolve()
        if not path.exists() : 
            raise FileNotFoundError(
                f"{path} não existe. Rode antes: bash setup_sql.sh"
            )
        if str(path) not in sys.path : 
            sys.path.insert(0 , str(path))
        (path / "agent" / "config" / "models.yaml").write_text(
            self.server.models_yaml() , 
            encoding="utf-8"
        )
        self.runner = importlib.import_module(
            "agent.cli.eval_sql_benchmark"
        )
        profile = self.runner.load_database_profile(self.config.database)
        self.questions = self.runner.load_json_list(
            self.runner.default_dataset_path(profile)
        )

    def run(
        self , 
        model : str , 
        size : int | None = None , 
        round_id : int = 1
    ) -> dict[str , float] : 
        folder = self.folder(model , round_id)
        self.check_settings(folder , model)
        questions = self.sample(size)
        done = {row["id"] for row in self.read(model , round_id)}
        pending = [
            question for question in questions
            if question["id"] not in done
        ]
        if len(pending) < len(questions) : 
            print(f"Retomando: faltam {len(pending)}")
        if pending : 
            self.check_database()
            self.server.start(model)
            self.answer(pending , folder)

        selected = {question["id"] for question in questions}
        rows = [
            row for row in self.read(model , round_id)
            if row["id"] in selected
        ]
        metrics = self.metric.compute(rows)
        self.report(model , rows , metrics)
        return metrics

    def folder(self , model : str , round_id : int) -> Path : 
        return self.output_dir / model / f"round_{round_id}"

    def sample(self , size : int | None) -> list[dict] : 
        """Perguntas espaçadas, para incluir todos os tipos."""
        total = len(self.questions)
        size = min(size or total , total)
        return [
            self.questions[index * total // size]
            for index in range(size)
        ]

    def check_settings(self , folder : Path , model : str) -> None : 
        """Impede misturar respostas geradas com outra configuração."""
        settings = {
            "model" : self.config.models[model].model_dump() , 
            "database" : self.config.database , 
            "max_iterations" : self.config.max_iterations , 
            "server" : self.config.server.model_dump(mode="json")
        }
        path = folder / "settings.json"
        if path.exists() : 
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved != settings : 
                raise RuntimeError(
                    f"{folder} foi gerada com outra configuração. "
                    "Use outro round_id."
                )
            return
        folder.mkdir(parents=True , exist_ok=True)
        path.write_text(json.dumps(settings , indent=2) , encoding="utf-8")

    def check_database(self) -> None : 
        result = self.runner.execute_sql_result(
            "SELECT 1 FROM dim_estado LIMIT 1" , 
            self.config.database , 
            None , 
            None
        )
        if not result["success"] : 
            raise RuntimeError(
                "O banco não respondeu. Rode de novo: bash setup_sql.sh\n"
                f"{result['error']}"
            )

    def answer(self , pending : list[dict] , folder : Path) -> None : 
        workers = self.config.server.parallel
        pool = ThreadPoolExecutor(max_workers=workers)
        futures = [
            pool.submit(self.evaluate , question) for question in pending
        ]
        path = folder / "predictions.jsonl"
        try : 
            with open(path , "a" , encoding="utf-8") as file : 
                file.write("\n")  # isola uma linha cortada por queda
                for future in tqdm(
                    as_completed(futures) , 
                    total=len(futures) , 
                    desc="Avaliando"
                ) : 
                    row = self.build_row(future.result() , folder)
                    file.write(json.dumps(row , ensure_ascii=False) + "\n")
                    file.flush()
        finally : 
            # Em caso de queda, não começa as perguntas que faltam
            pool.shutdown(wait=False , cancel_futures=True)

    def evaluate(self , question : dict) -> dict : 
        start = time.time()
        record = self.runner.evaluate_row_with_retries(
            question , 
            model_index=0 , 
            model_ref=ModelServer.ALIAS , 
            database=self.config.database , 
            schema=None , 
            sql_timeout=None , 
            max_iterations=self.config.max_iterations , 
            agent_verbose=0 , 
            max_semantic_attempts=1
        )
        self.check_failure(record)
        record["seconds"] = round(time.time() - start , 1)
        return record

    def check_failure(self , record : dict) -> None : 
        """Queda do servidor ou do banco não conta como erro do modelo."""
        failed = record["status"] in ("error" , "exception")
        if failed and not self.server.healthy() : 
            raise RuntimeError(
                f"O servidor do modelo caiu. Veja {self.server.log_path}"
            )
        if record.get("gold_sql_executed") is False : 
            raise RuntimeError(
                "O gabarito não executou no banco: "
                f"{record['gold_sql_error']}"
            )

    def build_row(self , record : dict , folder : Path) -> dict : 
        conversation = record["conversation_json"]
        if conversation : 
            source = self.runner.resolve_agent_path(conversation)
            target = folder / "conversations" / f"{record['id']}.json"
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source , target)
        return {
            "id" : record["id"] , 
            "type" : record["expected_row_type"] , 
            "difficulty" : record["dificuldade"] , 
            "question" : record["pergunta"] , 
            "expected" : record["expected_sql"] , 
            "answered" : record["model_category"] , 
            "sql" : record["generated_sql"] , 
            "correct" : record["is_correct"] , 
            "strict" : record.get("strict_match" , False) , 
            "agent_error" : record["model_category"] == "error" , 
            "message" : record["error_msg"] , 
            "seconds" : record["seconds"]
        }

    def read(self , model : str , round_id : int = 1) -> list[dict] : 
        path = self.folder(model , round_id) / "predictions.jsonl"
        if not path.exists() : 
            return []
        rows = {}
        for line in path.read_text(encoding="utf-8").split("\n") : 
            try : 
                row = json.loads(line)
            except json.JSONDecodeError : 
                continue  # linha vazia ou cortada por uma queda
            rows[row["id"]] = row
        return list(rows.values())

    def errors(self , model : str , round_id : int = 1) -> list[dict] : 
        return [
            row for row in self.read(model , round_id)
            if not row["correct"]
        ]

    def compare(
        self , 
        first : str = "qwen3.5-4b" , 
        second : str = "s5-nano" , 
        round_id : int = 1
    ) -> dict : 
        """Responde à pergunta norteadora com os resultados salvos."""
        result = self.metric.compare(
            self.read(first , round_id) , 
            self.read(second , round_id)
        )
        print(f"{result['questions']} perguntas em comum")
        print(f"{first:<32} {result['first']:>4} acertos")
        print(f"{second:<32} {result['second']:>4} acertos")
        print(f"Só {first} acertou: {result['only_first']}")
        print(f"Só {second} acertou: {result['only_second']}")
        print(f"p = {result['p_value']:.3f}")
        if result["questions"] == len(self.questions) : 
            print("\nReferência do autor (acerto geral)")
            for name , value in self.metric.REFERENCE.items() : 
                print(f"{name:<32} {value:.1f}%")
        return result

    def report(
        self , 
        model : str , 
        rows : list[dict] , 
        metrics : dict[str , float]
    ) -> None : 
        print(f"\n{model} | {len(rows)} perguntas")
        for name , value in metrics.items() : 
            text = "n/a" if value is None else f"{value:.1%}"
            print(f"{name:<16} {text:>7}")
        minutes = sum(row["seconds"] for row in rows) / len(rows) / 60
        print(f"Média por pergunta: {minutes:.1f} min")
