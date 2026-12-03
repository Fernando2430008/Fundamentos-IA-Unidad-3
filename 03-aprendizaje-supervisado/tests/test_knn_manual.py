"""Pruebas unitarias para knn_manual.py."""

import ast
from pathlib import Path

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

import knn_manual
from knn_manual import KNNManual, calcular_distancias, comparar_distancias


def test_no_importa_sklearn_neighbors() -> None:
    """Verifica con AST que knn_manual.py no importe sklearn.neighbors."""
    codigo = Path(knn_manual.__file__).read_text(encoding="utf-8")
    arbol = ast.parse(codigo)
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            for alias in nodo.names:
                assert not alias.name.startswith("sklearn.neighbors")
        elif isinstance(nodo, ast.ImportFrom):
            modulo = nodo.module or ""
            assert not modulo.startswith("sklearn.neighbors")
            if modulo == "sklearn":
                assert all(alias.name != "neighbors" for alias in nodo.names)


def test_calcular_distancias_euclidiana_manhattan_minkowski() -> None:
    """Comprueba las tres métricas contra cálculos analíticos."""
    a = np.array([[0.0, 0.0], [1.0, 2.0]])
    b = np.array([[3.0, 4.0]])

    d_euc = calcular_distancias(a, b, metrica="euclidean")
    assert np.allclose(d_euc, [[5.0], [np.sqrt(8.0)]])

    d_man = calcular_distancias(a, b, metrica="manhattan")
    assert np.allclose(d_man, [[7.0], [4.0]])

    d_min = calcular_distancias(a, b, metrica="minkowski", p=3.0)
    esperado = [[(27.0 + 64.0) ** (1.0 / 3.0)], [(8.0 + 8.0) ** (1.0 / 3.0)]]
    assert np.allclose(d_min, esperado)


@pytest.mark.parametrize(
    ("metrica_manual", "metrica_sklearn", "p"),
    [
        ("euclidean", "euclidean", 2.0),
        ("manhattan", "manhattan", 1.0),
        ("minkowski", "minkowski", 3.0),
    ],
)
def test_knn_manual_coincide_con_sklearn(
    metrica_manual: str, metrica_sklearn: str, p: float
) -> None:
    """Valida que KNNManual produzca las mismas predicciones que scikit-learn."""
    rng = np.random.default_rng(7)
    X_train = rng.normal(size=(40, 3))
    y_train = (X_train[:, 0] + 0.5 * X_train[:, 1] > 0).astype(int)
    X_test = rng.normal(size=(15, 3))

    manual = KNNManual(k=5, metrica=metrica_manual, p=p).fit(X_train, y_train)
    ref = KNeighborsClassifier(n_neighbors=5, metric=metrica_sklearn, p=p).fit(
        X_train, y_train
    )

    np.testing.assert_array_equal(manual.predict(X_test), ref.predict(X_test))
    np.testing.assert_allclose(manual.predict_proba(X_test), ref.predict_proba(X_test))


def test_knn_manual_validaciones() -> None:
    """Verifica errores esperados ante parámetros inválidos o uso sin fit."""
    with pytest.raises(ValueError):
        KNNManual(k=0)
    with pytest.raises(ValueError):
        KNNManual(k=3, metrica="chebyshev")
    with pytest.raises(ValueError):
        KNNManual(k=3, metrica="minkowski", p=0)

    modelo = KNNManual(k=3)
    with pytest.raises(RuntimeError):
        modelo.predict(np.array([[0.0, 1.0]]))

    with pytest.raises(ValueError):
        modelo.fit(np.array([[0.0, 1.0], [1.0, 2.0]]), np.array([0, 1]))


def test_comparar_distancias_genera_tabla_y_grafica(tmp_path: Path) -> None:
    """Ejecuta la comparación completa y verifica la gráfica generada."""
    ruta_img = tmp_path / "comparacion.png"
    tabla, detalles = comparar_distancias(
        k=7,
        n_samples=160,
        noise=0.25,
        p_minkowski=3.0,
        random_state=42,
        ruta_grafica=ruta_img,
    )

    assert len(tabla) == 3
    assert {"distancia", "accuracy_test", "f1_test"}.issubset(tabla.columns)
    assert (tabla["accuracy_test"] > 0.75).all()
    assert len(detalles) == 3
    assert ruta_img.exists() and ruta_img.stat().st_size > 0
