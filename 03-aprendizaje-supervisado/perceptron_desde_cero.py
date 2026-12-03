"""Implementación desde cero de un Perceptrón simple con NumPy.

Incluye entrenamiento por épocas con registro de pesos, sesgo y errores,
evaluación sobre un conjunto binario linealmente separable y demostración
de la limitación del perceptrón simple frente al problema lógico XOR.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


class PerceptronManual:
    """Perceptrón binario simple implementado desde cero con NumPy."""

    def __init__(
        self,
        tasa_aprendizaje: float = 0.1,
        max_epocas: int = 50,
        random_state: int = 42,
        barajar: bool = True,
    ) -> None:
        if tasa_aprendizaje <= 0:
            raise ValueError("La tasa de aprendizaje debe ser mayor que 0.")
        if int(max_epocas) < 1:
            raise ValueError("max_epocas debe ser >= 1.")

        self.tasa_aprendizaje = float(tasa_aprendizaje)
        self.max_epocas = int(max_epocas)
        self.random_state = int(random_state)
        self.barajar = bool(barajar)

        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.classes_: np.ndarray | None = None
        self.errores_por_epoca_: list[int] = []
        self.pesos_por_epoca_: list[np.ndarray] = []
        self.sesgos_por_epoca_: list[float] = []
        self.convergio_: bool = False
        self.epocas_ejecutadas_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PerceptronManual":
        """Entrena el perceptrón registrando pesos, sesgo y errores por época."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2:
            raise ValueError("X debe ser una matriz bidimensional.")
        if y_arr.ndim != 1 or len(y_arr) != len(X_arr):
            raise ValueError("y debe ser un vector unidimensional del mismo largo que X.")

        clases = np.unique(y_arr)
        if len(clases) != 2:
            raise ValueError("PerceptronManual requiere exactamente 2 clases.")

        self.classes_ = clases
        y_bin = np.where(y_arr == clases[1], 1, 0)

        rng = np.random.default_rng(self.random_state)
        self.w_ = rng.normal(loc=0.0, scale=0.01, size=X_arr.shape[1])
        self.b_ = 0.0

        self.errores_por_epoca_ = []
        self.pesos_por_epoca_ = []
        self.sesgos_por_epoca_ = []
        self.convergio_ = False
        self.epocas_ejecutadas_ = 0

        for epoca in range(1, self.max_epocas + 1):
            indices = np.arange(len(X_arr))
            if self.barajar:
                rng.shuffle(indices)

            errores = 0
            for idx in indices:
                xi = X_arr[idx]
                yi = int(y_bin[idx])
                activacion = float(np.dot(xi, self.w_) + self.b_)
                y_pred = 1 if activacion >= 0.0 else 0
                actualizacion = self.tasa_aprendizaje * (yi - y_pred)
                if actualizacion != 0.0:
                    self.w_ = self.w_ + actualizacion * xi
                    self.b_ = self.b_ + actualizacion
                    errores += 1

            self.errores_por_epoca_.append(errores)
            self.pesos_por_epoca_.append(self.w_.copy())
            self.sesgos_por_epoca_.append(float(self.b_))
            self.epocas_ejecutadas_ = epoca

            if errores == 0:
                self.convergio_ = True
                break

        return self

    def net_input(self, X: np.ndarray) -> np.ndarray:
        """Calcula la combinación lineal z = X @ w + b."""
        if self.w_ is None:
            raise RuntimeError("El perceptrón no ha sido entrenado. Llama a fit() primero.")
        X_arr = np.asarray(X, dtype=float)
        return X_arr @ self.w_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice etiquetas binarias usando la función escalón."""
        if self.classes_ is None:
            raise RuntimeError("El perceptrón no ha sido entrenado. Llama a fit() primero.")
        z = self.net_input(X)
        indices = np.where(z >= 0.0, 1, 0)
        return self.classes_[indices]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Devuelve la exactitud (accuracy) de clasificación."""
        return float(np.mean(self.predict(X) == np.asarray(y)))


def generar_datos_linealmente_separables(
    n_por_clase: int = 60,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera un dataset 2D binario claramente separable de forma lineal."""
    rng = np.random.default_rng(random_state)
    c0 = rng.normal(loc=[-2.0, -2.0], scale=0.65, size=(n_por_clase, 2))
    c1 = rng.normal(loc=[2.0, 2.0], scale=0.65, size=(n_por_clase, 2))
    X = np.vstack([c0, c1])
    y = np.concatenate([np.zeros(n_por_clase, dtype=int), np.ones(n_por_clase, dtype=int)])
    return X, y


def generar_datos_xor() -> tuple[np.ndarray, np.ndarray]:
    """Devuelve la tabla de verdad XOR en 2D."""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=float)
    y = np.array([0, 1, 1, 0], dtype=int)
    return X, y


def ejecutar_experimentos(
    ruta_grafica: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Ejecuta los experimentos linealmente separable y XOR."""
    X_lin, y_lin = generar_datos_linealmente_separables(n_por_clase=60, random_state=42)
    p_lin = PerceptronManual(tasa_aprendizaje=0.1, max_epocas=50, random_state=42)
    p_lin.fit(X_lin, y_lin)

    X_xor, y_xor = generar_datos_xor()
    p_xor = PerceptronManual(tasa_aprendizaje=0.1, max_epocas=40, random_state=42)
    p_xor.fit(X_xor, y_xor)

    resultados = {
        "lineal": {
            "modelo": p_lin,
            "X": X_lin,
            "y": y_lin,
            "accuracy": p_lin.score(X_lin, y_lin),
        },
        "xor": {
            "modelo": p_xor,
            "X": X_xor,
            "y": y_xor,
            "accuracy": p_xor.score(X_xor, y_xor),
        },
    }

    if ruta_grafica is not None:
        _graficar_resultados(resultados, Path(ruta_grafica))

    return resultados


def _graficar_frontera(
    ax: plt.Axes,
    modelo: PerceptronManual,
    X: np.ndarray,
    y: np.ndarray,
    titulo: str,
) -> None:
    """Dibuja puntos, regiones de decisión y recta separadora del perceptrón."""
    x_min, x_max = X[:, 0].min() - 0.8, X[:, 0].max() + 0.8
    y_min, y_max = X[:, 1].min() - 0.8, X[:, 1].max() + 0.8
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 180),
        np.linspace(y_min, y_max, 180),
    )
    regiones = modelo.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, regiones, levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.22)

    for clase, color, marcador in [(0, "tab:blue", "o"), (1, "tab:red", "s")]:
        pts = X[y == clase]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            c=color,
            marker=marcador,
            s=55,
            edgecolors="white",
            linewidths=0.6,
            label=f"Clase {clase}",
        )

    assert modelo.w_ is not None
    w1, w2 = modelo.w_
    if abs(w2) > 1e-8:
        xs = np.linspace(x_min, x_max, 100)
        ys = -(w1 * xs + modelo.b_) / w2
        ax.plot(xs, ys, "k--", linewidth=1.6, label="Frontera w·x + b = 0")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.2)


def _graficar_resultados(
    resultados: dict[str, dict[str, Any]],
    ruta_grafica: Path,
) -> None:
    """Genera una figura 2x3 con frontera, curva de error y evolución de pesos/sesgo."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    casos = [
        ("lineal", "Caso Linealmente Separable"),
        ("xor", "Limitación con Compuerta XOR"),
    ]

    for fila, (clave, etiqueta) in enumerate(casos):
        info = resultados[clave]
        modelo: PerceptronManual = info["modelo"]
        X = info["X"]
        y = info["y"]
        epocas = np.arange(1, len(modelo.errores_por_epoca_) + 1)

        _graficar_frontera(
            axes[fila, 0],
            modelo,
            X,
            y,
            titulo=f"{etiqueta}\nAcc = {info['accuracy']:.2f} | Convergió = {modelo.convergio_}",
        )

        ax_err = axes[fila, 1]
        ax_err.plot(epocas, modelo.errores_por_epoca_, "o-", color="tab:purple")
        ax_err.set_title(f"Errores por época - {etiqueta}", fontsize=10)
        ax_err.set_xlabel("Época")
        ax_err.set_ylabel("Errores de clasificación")
        ax_err.set_ylim(-0.2, max(modelo.errores_por_epoca_) + 1)
        ax_err.grid(alpha=0.25)

        ax_pesos = axes[fila, 2]
        pesos = np.vstack(modelo.pesos_por_epoca_)
        ax_pesos.plot(epocas, pesos[:, 0], "o-", label="w1")
        ax_pesos.plot(epocas, pesos[:, 1], "s-", label="w2")
        ax_pesos.plot(epocas, modelo.sesgos_por_epoca_, "^--", label="sesgo (b)")
        ax_pesos.set_title(f"Evolución de pesos y sesgo - {etiqueta}", fontsize=10)
        ax_pesos.set_xlabel("Época")
        ax_pesos.set_ylabel("Valor del parámetro")
        ax_pesos.legend(fontsize=8)
        ax_pesos.grid(alpha=0.25)

    fig.suptitle(
        "Perceptrón Simple desde Cero (NumPy): Separabilidad Lineal vs XOR",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    ruta_grafica.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_grafica, dpi=150)
    plt.close(fig)


def main() -> None:
    """Ejecuta los experimentos del perceptrón y guarda la gráfica comparativa."""
    ruta_salida = Path(__file__).resolve().parent / "perceptron_resultados.png"
    resultados = ejecutar_experimentos(ruta_grafica=ruta_salida)

    for nombre, clave in [
        ("Dataset Linealmente Separable", "lineal"),
        ("Compuerta Lógica XOR (No Lineal)", "xor"),
    ]:
        info = resultados[clave]
        modelo: PerceptronManual = info["modelo"]
        print(f"=== {nombre} ===")
        print(f"Épocas ejecutadas: {modelo.epocas_ejecutadas_} | Convergió: {modelo.convergio_}")
        print(f"Exactitud final: {info['accuracy']:.4f}")
        print(f"Pesos finales w: {np.round(modelo.w_, 4)} | Sesgo final b: {modelo.b_:.4f}")
        print(f"Errores por época: {modelo.errores_por_epoca_}\n")

    print(f"Gráfica guardada en: {ruta_salida}")


if __name__ == "__main__":
    main()
