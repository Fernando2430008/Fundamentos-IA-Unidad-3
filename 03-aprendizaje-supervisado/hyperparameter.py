"""Optimización de hiperparámetros para AdaBoost sobre el dataset Wine.

Compara tres estrategias:
1. Modelo base con hiperparámetros por defecto.
2. Búsqueda exhaustiva en malla (``GridSearchCV``).
3. Búsqueda evolutiva directa con algoritmo genético (``DEAP``).

Compatible con scikit-learn >= 1.8 (donde ``AdaBoostClassifier`` eliminó el
parámetro ``algorithm``) así como con versiones anteriores.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from deap import algorithms, base, creator, tools
from sklearn import datasets, model_selection
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

try:
    from evolutionary_search import EvolutionaryAlgorithmSearchCV
except ImportError:
    EvolutionaryAlgorithmSearchCV = None


@dataclass
class HyperparameterSummary:
    """Resumen de resultados de búsqueda de hiperparámetros."""

    default_score: float
    grid_best_params: dict[str, Any]
    grid_best_score: float
    grid_time_s: float
    ga_grid_best_params: dict[str, Any] | None
    ga_grid_best_score: float | None
    ga_grid_time_s: float | None
    deap_best_params: dict[str, Any]
    deap_best_score: float
    deap_time_s: float
    deap_generations: list[int]
    deap_max_history: list[float]
    deap_avg_history: list[float]


def _make_adaboost(
    n_estimators: int = 50,
    learning_rate: float = 1.0,
    max_depth: int = 1,
    random_state: int = 42,
) -> AdaBoostClassifier:
    """Construye AdaBoostClassifier compatible con cualquier versión de scikit-learn."""
    estimator = DecisionTreeClassifier(max_depth=int(max_depth), random_state=random_state)
    params = AdaBoostClassifier().get_params()
    kwargs: dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "learning_rate": float(learning_rate),
        "random_state": random_state,
    }
    if "estimator" in params:
        kwargs["estimator"] = estimator
    else:
        kwargs["base_estimator"] = estimator
    if "algorithm" in params:
        kwargs["algorithm"] = "SAMME"
    return AdaBoostClassifier(**kwargs)


def run_hyperparameter_search(
    pop_size: int = 12,
    generations: int = 4,
    cv_splits: int = 5,
    random_state: int = 42,
    output_plot: Path | str | None = None,
) -> HyperparameterSummary:
    """Ejecuta evaluación base, GridSearchCV y búsqueda genética con DEAP."""
    wine = datasets.load_wine()
    X, y = wine.data, wine.target
    kfold = model_selection.KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    base_classifier = _make_adaboost(random_state=random_state)

    print(f"Dataset Wine cargado: {X.shape[0]} muestras, {X.shape[1]} características.", flush=True)

    default_score = float(
        model_selection.cross_val_score(
            base_classifier, X, y, cv=kfold, scoring="accuracy"
        ).mean()
    )
    print(f"Precisión (Accuracy) con hiperparámetros por defecto: {default_score:.4f}", flush=True)

    # Malla compartida (incluye profundidad del árbol base para enriquecer la búsqueda)
    est_key = "estimator__max_depth" if "estimator" in base_classifier.get_params() else "base_estimator__max_depth"
    param_grid = {
        "n_estimators": [15, 30, 50],
        "learning_rate": [0.05, 0.2, 0.5, 1.0],
        est_key: [1, 2],
    }

    start_time = time.perf_counter()
    grid_search = GridSearchCV(
        estimator=base_classifier,
        param_grid=param_grid,
        cv=kfold,
        scoring="accuracy",
        n_jobs=1,
    )
    grid_search.fit(X, y)
    grid_time = time.perf_counter() - start_time

    print("\n=== Búsqueda en Malla Convencional (Exhaustiva) ===")
    print(f"Mejores parámetros: {grid_search.best_params_}")
    print(f"Mejor Precisión: {grid_search.best_score_:.4f}")
    print(f"Tiempo transcurrido: {grid_time:.2f} s\n")

    ga_grid_params: dict[str, Any] | None = None
    ga_grid_score: float | None = None
    ga_grid_time: float | None = None

    if EvolutionaryAlgorithmSearchCV is not None:
        start_time = time.perf_counter()
        cv_ga = EvolutionaryAlgorithmSearchCV(
            estimator=base_classifier,
            params=param_grid,
            cv=kfold,
            scoring="accuracy",
            population_size=pop_size,
            gene_mutation_prob=0.30,
            tournament_size=2,
            generations_number=generations,
            verbose=False,
        )
        cv_ga.fit(X, y)
        ga_grid_time = time.perf_counter() - start_time
        ga_grid_params = dict(cv_ga.best_params_)
        ga_grid_score = float(cv_ga.best_score_)
        print("=== Búsqueda en Malla Guiada por Algoritmo Genético ===")
        print(f"Mejores parámetros: {ga_grid_params}")
        print(f"Mejor Precisión: {ga_grid_score:.4f}")
        print(f"Tiempo transcurrido: {ga_grid_time:.2f} s\n")
    else:
        print("sklearn-deap no está instalado; se continúa con DEAP directo.\n")

    # Búsqueda directa continua/entera con DEAP: [n_estimators, learning_rate, max_depth]
    bounds_low = [5.0, 0.01, 1.0]
    bounds_high = [100.0, 1.20, 4.0]
    num_params = len(bounds_low)

    def convert_params(individual: list[float]) -> tuple[int, float, int]:
        n_est = max(1, int(round(np.clip(individual[0], bounds_low[0], bounds_high[0]))))
        lr = float(np.clip(individual[1], bounds_low[1], bounds_high[1]))
        depth = max(1, int(round(np.clip(individual[2], bounds_low[2], bounds_high[2]))))
        return n_est, lr, depth

    def evaluate_classifier(individual: list[float]) -> tuple[float]:
        n_est, lr, depth = convert_params(individual)
        clf = _make_adaboost(
            n_estimators=n_est,
            learning_rate=lr,
            max_depth=depth,
            random_state=random_state,
        )
        score = float(
            model_selection.cross_val_score(clf, X, y, cv=kfold, scoring="accuracy").mean()
        )
        return (score,)

    random.seed(random_state)
    np.random.seed(random_state)

    if not hasattr(creator, "FitnessMaxWine"):
        creator.create("FitnessMaxWine", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "IndividualWine"):
        creator.create("IndividualWine", list, fitness=creator.FitnessMaxWine)

    toolbox = base.Toolbox()
    toolbox.register(
        "individualCreator",
        tools.initIterate,
        creator.IndividualWine,
        lambda: [random.uniform(low, high) for low, high in zip(bounds_low, bounds_high)],
    )
    toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)
    toolbox.register("evaluate", evaluate_classifier)
    toolbox.register("select", tools.selTournament, tournsize=2)
    toolbox.register(
        "mate",
        tools.cxSimulatedBinaryBounded,
        low=bounds_low,
        up=bounds_high,
        eta=20.0,
    )
    toolbox.register(
        "mutate",
        tools.mutPolynomialBounded,
        low=bounds_low,
        up=bounds_high,
        eta=20.0,
        indpb=1.0 / num_params,
    )

    population = toolbox.populationCreator(n=pop_size)
    hall_of_fame = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", np.max)
    stats.register("avg", np.mean)

    start_time = time.perf_counter()
    population, logbook = algorithms.eaSimple(
        population,
        toolbox,
        cxpb=0.85,
        mutpb=0.20,
        ngen=generations,
        stats=stats,
        halloffame=hall_of_fame,
        verbose=True,
    )
    deap_time = time.perf_counter() - start_time

    best_ind = hall_of_fame[0]
    best_n_est, best_lr, best_depth = convert_params(best_ind)
    deap_score = float(best_ind.fitness.values[0])
    deap_params = {
        "n_estimators": best_n_est,
        "learning_rate": round(best_lr, 4),
        "max_depth": best_depth,
    }

    print("\n=== Resultado de la Búsqueda Genética Directa (DEAP) ===")
    print(f"Mejor solución: {deap_params}")
    print(f"Precisión (Accuracy) alcanzada: {deap_score:.4f}")
    print(f"Tiempo transcurrido: {deap_time:.2f} s")

    summary = HyperparameterSummary(
        default_score=default_score,
        grid_best_params=dict(grid_search.best_params_),
        grid_best_score=float(grid_search.best_score_),
        grid_time_s=grid_time,
        ga_grid_best_params=ga_grid_params,
        ga_grid_best_score=ga_grid_score,
        ga_grid_time_s=ga_grid_time,
        deap_best_params=deap_params,
        deap_best_score=deap_score,
        deap_time_s=deap_time,
        deap_generations=[int(row["gen"]) for row in logbook],
        deap_max_history=[float(row["max"]) for row in logbook],
        deap_avg_history=[float(row["avg"]) for row in logbook],
    )

    if output_plot is not None:
        plot_hyperparameter_comparison(summary, output_plot)

    return summary


def plot_hyperparameter_comparison(
    summary: HyperparameterSummary, save_path: Path | str
) -> Path:
    """Genera gráfica comparativa entre estrategias y evolución DEAP."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_bar, ax_evo) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=130)

    labels = ["Base\n(defecto)", "GridSearchCV\n(exhaustiva)", "DEAP AG\n(evolutiva)"]
    scores = [summary.default_score, summary.grid_best_score, summary.deap_best_score]
    colors = ["#64748b", "#2563eb", "#059669"]

    bars = ax_bar.bar(labels, scores, color=colors, width=0.55)
    ax_bar.set_ylim(max(0.0, min(scores) - 0.06), 1.02)
    ax_bar.set_ylabel("Exactitud promedio (CV 5-fold)")
    ax_bar.set_title("Comparación de exactitud — Wine + AdaBoost")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, scores):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.004,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax_evo.plot(
        summary.deap_generations,
        summary.deap_max_history,
        "o-",
        color="#059669",
        linewidth=2.0,
        label="Mejor individuo",
    )
    ax_evo.plot(
        summary.deap_generations,
        summary.deap_avg_history,
        "s--",
        color="#d97706",
        linewidth=1.6,
        label="Promedio poblacional",
    )
    ax_evo.set_title("Evolución del ajuste de hiperparámetros (DEAP)")
    ax_evo.set_xlabel("Generación")
    ax_evo.set_ylabel("Exactitud (CV)")
    ax_evo.grid(True, linestyle="--", alpha=0.4)
    ax_evo.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"Gráfica guardada en: {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optimización de hiperparámetros en AdaBoost (GridSearchCV vs DEAP)."
    )
    parser.add_argument("--pop-size", type=int, default=12, help="Tamaño de población DEAP.")
    parser.add_argument("--generations", type=int, default=4, help="Número de generaciones DEAP.")
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path(__file__).resolve().parent / "hyperparameter_comparacion.png",
        help="Ruta para guardar la gráfica comparativa.",
    )
    args = parser.parse_args(argv)

    run_hyperparameter_search(
        pop_size=args.pop_size,
        generations=args.generations,
        output_plot=args.salida,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
