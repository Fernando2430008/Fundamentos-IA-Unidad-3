"""Pruebas unitarias para hyperparameter.py."""

from pathlib import Path

import hyperparameter


def test_run_hyperparameter_search_generates_summary_and_plot(tmp_path: Path) -> None:
    salida = tmp_path / "hp.png"
    summary = hyperparameter.run_hyperparameter_search(
        pop_size=6,
        generations=2,
        cv_splits=3,
        random_state=42,
        output_plot=salida,
    )
    assert 0.8 <= summary.default_score <= 1.0
    assert summary.grid_best_score >= summary.default_score - 0.05
    assert summary.deap_best_score >= summary.default_score - 0.05
    assert len(summary.deap_generations) == 3  # gen 0, 1, 2
    assert salida.exists() and salida.stat().st_size > 1000
