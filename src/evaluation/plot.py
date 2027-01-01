import json
import math

from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from src.settings import Config

class Tucano2Plot : 
    """Gráficos do benchmark, a partir do que `Tucano2Eval` salvou.

    - comparison : acerto por categoria, modelo original x adapters
    - errors : onde cada modelo erra

    Só entram avaliações terminadas. Em cada categoria os modelos são
    comparados na mesma quantidade de exemplos, a maior em comum.
    """
    COLORS = ("#257de0" , "#f47230" , "#00b894" , "#f2a600")
    INK = "#191919"
    MUTED = "#666666"
    GRID = "#e6e6e6"
    SCALE = LinearSegmentedColormap.from_list(
        "blue" , 
        ["#ffffff" , "#9dc8f7" , "#257de0" , "#0e3d7e"]
    )
    ERRORS = (
        "não chamou" , 
        "chamou sem\nprecisar" , 
        "resposta\ninválida" , 
        "nº de chamadas\nerrado" , 
        "função\nerrada" , 
        "argumentos\nerrados"
    )

    def __init__(
        self , 
        config : Config , 
        results_dir : str = "results" , 
        models : list[str] | None = None
    ):
        self.categories = config.experiment.benchmark.categories
        self.results_dir = Path(results_dir)
        self.models = models or self.find_models()
        self.rows = {}

        if not self.models : 
            raise FileNotFoundError(
                f"Nenhuma avaliação do benchmark em '{results_dir}'."
            )
        if len(self.models) > len(self.COLORS) : 
            raise ValueError(
                f"Escolha até {len(self.COLORS)} em `models`: {self.models}"
            )
        self.load()

    def find_models(self) -> list[str] : 
        """O modelo original ("base") vem sempre primeiro."""
        names = [
            folder.name for folder in self.results_dir.glob("*")
            if any(self.sizes(folder.name , item) for item in self.categories)
        ]
        return sorted(names , key=lambda name : (name != "base" , name))

    def sizes(self , model : str , category : str) -> set[int] : 
        """Tamanhos de amostra já avaliados até o fim."""
        sizes = set()
        for path in (self.results_dir / model).glob("*/metrics.json") : 
            name , _ , size = path.parent.name.rpartition("_")
            if name == category and size.isdigit() : 
                sizes.add(int(size))
        return sizes

    def load(self) -> None : 
        for category in self.categories : 
            sizes = {
                model : self.sizes(model , category) 
                for model in self.models
            }
            common = set.intersection(*sizes.values())
            if not common : 
                if any(sizes.values()) : 
                    print(f"{category}: fora, falta avaliar em algum modelo")
                continue
            for model in self.models : 
                folder = f"{category}_{max(common)}"
                path = self.results_dir / model / folder
                text = (path / "predictions.jsonl").read_text(encoding="utf-8")
                self.rows[model , category] = [
                    json.loads(line) for line in text.split("\n") if line
                ]
        self.categories = [
            category for category in self.categories
            if (self.models[0] , category) in self.rows
        ]
        if not self.categories : 
            raise ValueError(
                "Nenhuma categoria avaliada com o mesmo `size` nos modelos."
            )

    @classmethod
    def error_type(cls , scores : dict) -> str | None : 
        """Primeiro motivo do erro, ou None se o exemplo está certo."""
        missed , extra , invalid , count , name , arguments = cls.ERRORS
        if not scores["finished_thinking"] : 
            return invalid
        if "exact_match" not in scores : 
            return None if scores["decision_accuracy"] else extra
        if scores["exact_match"] : 
            return None
        if not scores["decision_accuracy"] : 
            return missed
        if not scores["valid_call"] : 
            return invalid
        if not scores["count_accuracy"] : 
            return count
        return arguments if scores["name_accuracy"] else name

    def count(self , model : str , category : str , error) -> int : 
        return sum(
            self.error_type(row["scores"]) == error 
            for row in self.rows[model , category]
        )

    @staticmethod
    def interval(hits : int , total : int) -> tuple[float , float] : 
        """Intervalo de confiança de 95% (Wilson)."""
        z = 1.96
        rate = hits / total
        scale = 1 + z ** 2 / total
        center = (rate + z ** 2 / (2 * total)) / scale
        margin = z / scale * math.sqrt(
            rate * (1 - rate) / total + z ** 2 / (4 * total ** 2)
        )
        return max(0.0 , center - margin) , min(1.0 , center + margin)

    def comparison(self) -> Figure : 
        """Barras com o acerto e o intervalo de 95% de cada modelo."""
        height = 0.8 / max(len(self.models) , 2)
        figure , axis = plt.subplots(
            figsize=(8 , 1.6 + 0.3 * len(self.categories) * (
                max(len(self.models) , 2) + 0.6
            )) , 
            layout="constrained"
        )
        for i , model in enumerate(self.models) : 
            for j , category in enumerate(self.categories) : 
                total = len(self.rows[model , category])
                hits = self.count(model , category , None)
                low , high = self.interval(hits , total)
                y = j + (i - (len(self.models) - 1) / 2) * height
                axis.barh(
                    y , 
                    100 * hits / total , 
                    height=height * 0.88 , 
                    color=self.COLORS[i] , 
                    label=self.label(model) if j == 0 else None
                )
                axis.plot(
                    [100 * low , 100 * high] , 
                    [y , y] , 
                    color=self.INK , 
                    linewidth=1.2
                )
                axis.text(
                    100 * high + 1.5 , 
                    y , 
                    f"{100 * hits / total:.0f}%" , 
                    va="center" , 
                    color=self.INK , 
                    fontsize=9
                )
        axis.set_yticks(
            range(len(self.categories)) , 
            [self.category_label(item) for item in self.categories]
        )
        axis.invert_yaxis()
        axis.set_xlim(0 , 108)
        axis.set_xticks(
            range(0 , 101 , 25) , 
            [f"{value}%" for value in range(0 , 101 , 25)]
        )
        axis.grid(axis="x" , color=self.GRID , linewidth=0.8)
        self.clean(axis)
        figure.suptitle(
            "Exemplos corretos por categoria do BFCL" , 
            x=0.01 , ha="left" , color=self.INK , fontweight="bold"
        )
        axis.set_title(
            "Linha preta: intervalo de confiança de 95%" , 
            loc="left" , color=self.MUTED , fontsize=9
        )
        if len(self.models) > 1 : 
            figure.legend(
                loc="outside lower left" , 
                ncols=len(self.models) , 
                frameon=False , 
                labelcolor=self.INK , 
                fontsize=9
            )
        return self.save(figure , "comparison.png")

    def errors(self) -> Figure : 
        """Um quadro por modelo: categoria x tipo de erro."""
        figure , axes = plt.subplots(
            len(self.models) , 
            figsize=(
                8.5 , 
                1 + len(self.models) * (1 + 0.42 * len(self.categories))
            ) , 
            squeeze=False , 
            layout="constrained"
        )
        for axis , model in zip(axes[: , 0] , self.models) : 
            values = [
                [
                    100 * self.count(model , category , error) 
                    / len(self.rows[model , category])
                    for error in self.ERRORS
                ]
                for category in self.categories
            ]
            axis.imshow(
                values , cmap=self.SCALE , vmin=0 , vmax=100 , aspect="auto"
            )
            for y , line in enumerate(values) : 
                for x , value in enumerate(line) : 
                    axis.text(
                        x , 
                        y , 
                        f"{value:.0f}%" if value else "–" , 
                        ha="center" , 
                        va="center" , 
                        color="white" if value >= 55 else self.INK , 
                        fontsize=9
                    )
            axis.set_xticks(range(len(self.ERRORS)) , self.ERRORS)
            axis.set_yticks(
                range(len(self.categories)) , 
                [self.category_label(item) for item in self.categories]
            )
            axis.set_title(
                self.label(model) , loc="left" , color=self.INK , fontsize=10
            )
            # linhas brancas entre as células
            axis.set_xticks(
                [x - 0.5 for x in range(1 , len(self.ERRORS))] , minor=True
            )
            axis.set_yticks(
                [y - 0.5 for y in range(1 , len(self.categories))] , minor=True
            )
            axis.grid(which="minor" , color="white" , linewidth=2)
            axis.tick_params(which="minor" , length=0)
            self.clean(axis)
        figure.suptitle(
            "Tipos de erro (% dos exemplos da categoria)" , 
            x=0.01 , ha="left" , color=self.INK , fontweight="bold"
        )
        return self.save(figure , "errors.png")

    @staticmethod
    def label(model : str) -> str : 
        return "modelo original" if model == "base" else model

    def category_label(self , category : str) -> str : 
        return f"{category} (n={len(self.rows[self.models[0] , category])})"

    def clean(self , axis) -> None : 
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0 , colors=self.MUTED , labelsize=9)

    def save(self , figure : Figure , name : str) -> Figure : 
        folder = self.results_dir / "plots"
        folder.mkdir(parents=True , exist_ok=True)
        figure.savefig(folder / name , dpi=200 , facecolor="white")
        print(f"Salvo em: {folder / name}")
        return figure
