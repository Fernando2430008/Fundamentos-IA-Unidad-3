"""Pruebas unitarias para perceptron_desde_cero.py."""

from pathlib import Path

import numpy as np
import pytest

from perceptron_desde_cero import (
    PerceptronManual,
    ejecutar_experimentos,
    generar_datos_linealmente_separables,
    generar_datos_xor,
)


def test_perceptron_converge_en_datos_lineales() -> None:
    """El perceptrón simple debe converger y lograr 100% en datos separables."""
    X, y = generar_datos_linealmente_separables(n_por_clase=40, random_state=42)
    modelo = PerceptronManual(tasa_aprendizaje=0.1, max_epocas=50, random_state=42)
    modelo.fit(X, y)

    assert modelo.convergio_ is True
    assert modelo.errores_por_epoca_[-1] == 0
    assert modelo.score(X, y) == 1.0
    assert len(modelo.pesos_por_epoca_) == modelo.epocas_ejecutadas_
    assert len(modelo.sesgos_por_epoca_) == modelo.epocas_ejecutadas_


def test_perceptron_no_converge_en_xor() -> None:
    """Demuestra la limitación del perceptrón simple ante la compuerta XOR."""
    X_xor, y_xor = generar_datos_xor()
    modelo = PerceptronManual(tasa_aprendizaje=0.1, max_epocas=25, random_state=42)
    modelo.fit(X_xor, y_xor)

    assert modelo.convergio_ is False
    assert modelo.epocas_ejecutadas_ == 25
    assert all(err > 0 for err in modelo.errores_por_epoca_)
    assert modelo.score(X_xor, y_xor) < 1.0


def test_perceptron_etiquetas_personalizadas_y_validaciones() -> None:
    """Soporta etiquetas arbitrarias binarias y valida errores de uso."""
    X = np.array([[-2.0, -2.0], [-1.5, -1.0], [2.0, 2.0], [1.5, 1.0]])
    y = np.array([-1, -1, 1, 1])

    modelo = PerceptronManual(tasa_aprendizaje=0.2, max_epocas=20, random_state=0).fit(X, y)
    preds = modelo.predict(X)
    assert set(preds).issubset({-1, 1})
    assert modelo.score(X, y) == 1.0

    with pytest.raises(ValueError):
        PerceptronManual(tasa_aprendizaje=0.0)
    with pytest.raises(ValueError):
        PerceptronManual(max_epocas=0)
    with pytest.raises(RuntimeError):
        PerceptronManual().predict(X)
    with pytest.raises(ValueError):
        PerceptronManual().fit(X, np.array([0, 1, 2, 0]))


def test_ejecutar_experimentos_genera_grafica(tmp_path: Path) -> None:
    """Comprueba que ejecutar_experimentos produce la figura comparativa."""
    ruta_img = tmp_path / "perceptron.png"
    res = ejecutar_experimentos(ruta_grafica=ruta_img)

    assert res["lineal"]["modelo"].convergio_ is True
    assert res["lineal"]["accuracy"] == 1.0
    assert res["xor"]["modelo"].convergio_ is False
    assert ruta_img.exists() and ruta_img.stat().st_size > 0
