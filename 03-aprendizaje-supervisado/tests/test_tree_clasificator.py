"""Pruebas unitarias para tree_clasificator.py."""

from pathlib import Path

import pytest

from tree_clasificator import (
    cargar_dataset_tabular,
    ejecutar_flujo_clasificacion,
    evaluar_profundidades,
)


def test_cargar_dataset_tabular() -> None:
    """Verifica la carga de datasets tabulares integrados y error en uno inválido."""
    X_bc, y_bc, feats_bc, targets_bc = cargar_dataset_tabular("breast_cancer")
    assert X_bc.shape == (569, 30)
    assert len(y_bc) == 569
    assert len(feats_bc) == 30
    assert len(targets_bc) == 2

    X_wine, y_wine, feats_wine, targets_wine = cargar_dataset_tabular("wine")
    assert X_wine.shape == (178, 13)
    assert len(y_wine) == 178
    assert len(feats_wine) == 13
    assert len(targets_wine) == 3

    with pytest.raises(ValueError):
        cargar_dataset_tabular("desconocido")


def test_evaluar_profundidades_compara_modelos() -> None:
    """Comprueba la tabla comparativa de profundidades para Árbol y Random Forest."""
    X, y, _, _ = cargar_dataset_tabular("wine")
    tabla = evaluar_profundidades(
        X_train=X[:130],
        y_train=y[:130],
        X_test=X[130:],
        y_test=y[130:],
        profundidades=[2, 4, None],
        cv_splits=3,
        n_estimators=25,
        random_state=42,
    )

    assert len(tabla) == 6
    assert set(tabla["modelo"]) == {"Árbol de Decisión", "Random Forest"}
    assert {
        "train_accuracy",
        "cv_accuracy_mean",
        "cv_accuracy_std",
        "test_accuracy",
        "test_f1_macro",
    }.issubset(tabla.columns)


def test_ejecutar_flujo_clasificacion_genera_graficas_y_metricas(tmp_path: Path) -> None:
    """Verifica el flujo end-to-end y las dos gráficas de salida."""
    ruta_perf = tmp_path / "desempeno.png"
    ruta_arbol = tmp_path / "arbol.png"

    res = ejecutar_flujo_clasificacion(
        dataset="wine",
        profundidades=[2, 4, 6],
        n_estimators=40,
        cv_splits=4,
        random_state=42,
        ruta_desempeno=ruta_perf,
        ruta_arbol=ruta_arbol,
    )

    assert res["test_acc_dt"] >= 0.80
    assert res["test_acc_rf"] >= 0.90
    assert pytest.approx(res["importancias"]["importancia_rf"].sum(), rel=1e-4) == 1.0
    assert pytest.approx(res["importancias"]["importancia_dt"].sum(), rel=1e-4) == 1.0
    assert ruta_perf.exists() and ruta_perf.stat().st_size > 0
    assert ruta_arbol.exists() and ruta_arbol.stat().st_size > 0
