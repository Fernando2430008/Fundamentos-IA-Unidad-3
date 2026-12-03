"""Implementación desde cero de K-Nearest Neighbors (K-NN) con NumPy.

Soporta las distancias Euclidiana, Manhattan y Minkowski sin utilizar
``sklearn.neighbors`` y compara su desempeño sobre un conjunto sintético
con solapamiento (``make_moons``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

METRICAS_VALIDAS = {
    "euclidean": "euclidean",
    "euclidiana": "euclidean",
    "manhattan": "manhattan",
    "minkowski": "minkowski",
}


def normalizar_metrica(metrica: str) -> str:
    """Normaliza el nombre de la métrica de distancia."""
    clave = metrica.strip().lower()
    if clave not in METRICAS_VALIDAS:
        raise ValueError(
            f"Métrica '{metrica}' no soportada. Usa: {sorted(set(METRICAS_VALIDAS.values()))}."
        )
    return METRICAS_VALIDAS[clave]


def calcular_distancias(
    X_consulta: np.ndarray,
    X_referencia: np.ndarray,
    metrica: str = "euclidean",
    p: float = 3.0,
) -> np.ndarray:
    """Calcula la matriz de distancias entre muestras de consulta y referencia.

    Args:
        X_consulta: Arreglo ``(n_consulta, n_caracteristicas)``.
        X_referencia: Arreglo ``(n_referencia, n_caracteristicas)``.
        metrica: ``'euclidean'``, ``'manhattan'`` o ``'minkowski'``.
        p: Orden de la norma de Minkowski (debe ser ``> 0``).

    Returns:
        Matriz de distancias con forma ``(n_consulta, n_referencia)``.
    """
    metrica_norm = normalizar_metrica(metrica)
    if p <= 0:
        raise ValueError("El parámetro 'p' de Minkowski debe ser mayor que 0.")

    X_q = np.asarray(X_consulta, dtype=float)
    X_r = np.asarray(X_referencia, dtype=float)
    if X_q.ndim != 2 or X_r.ndim != 2:
        raise ValueError("Las matrices de entrada deben ser bidimensionales.")
    if X_q.shape[1] != X_r.shape[1]:
        raise ValueError("X_consulta y X_referencia deben tener el mismo número de columnas.")

    diferencias = np.abs(X_q[:, np.newaxis, :] - X_r[np.newaxis, :, :])
    if metrica_norm == "manhattan":
        return np.sum(diferencias, axis=2)
    if metrica_norm == "euclidean":
        return np.sqrt(np.sum(diferencias ** 2, axis=2))
    return np.power(np.sum(np.power(diferencias, p), axis=2), 1.0 / p)


class KNNManual:
    """Clasificador K-Nearest Neighbors implementado desde cero con NumPy."""

    def __init__(self, k: int = 5, metrica: str = "euclidean", p: float = 3.0) -> None:
        if int(k) < 1:
            raise ValueError("El número de vecinos 'k' debe ser >= 1.")
        self.k = int(k)
        self.metrica = normalizar_metrica(metrica)
        if p <= 0:
            raise ValueError("El parámetro 'p' de Minkowski debe ser mayor que 0.")
        self.p = float(p)
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNManual":
        """Almacena los datos de entrenamiento y las clases observadas."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2:
            raise ValueError("X debe ser una matriz bidimensional.")
        if y_arr.ndim != 1 or len(y_arr) != len(X_arr):
            raise ValueError("y debe ser un vector unidimensional del mismo tamaño que X.")
        if len(X_arr) < self.k:
            raise ValueError(
                f"k={self.k} no puede exceder el número de muestras ({len(X_arr)})."
            )
        self.X_train_ = X_arr.copy()
        self.y_train_ = y_arr.copy()
        self.classes_ = np.unique(y_arr)
        return self

    def _verificar_ajustado(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.X_train_ is None or self.y_train_ is None or self.classes_ is None:
            raise RuntimeError("El modelo no ha sido ajustado. Llama primero a fit().")
        return self.X_train_, self.y_train_, self.classes_

    def kneighbors(
        self,
        X: np.ndarray,
        n_neighbors: int | None = None,
        batch_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve distancias e índices de los k vecinos más cercanos."""
        X_train, _, _ = self._verificar_ajustado()
        k = self.k if n_neighbors is None else int(n_neighbors)
        if k < 1 or k > len(X_train):
            raise ValueError(f"n_neighbors={k} fuera de rango [1, {len(X_train)}].")

        X_arr = np.asarray(X, dtype=float)
        n_muestras = len(X_arr)
        dist_out = np.empty((n_muestras, k), dtype=float)
        idx_out = np.empty((n_muestras, k), dtype=int)

        for inicio in range(0, n_muestras, batch_size):
            fin = min(inicio + batch_size, n_muestras)
            dist_bloque = calcular_distancias(
                X_arr[inicio:fin], X_train, metrica=self.metrica, p=self.p
            )
            if k < len(X_train):
                parcial = np.argpartition(dist_bloque, kth=k - 1, axis=1)[:, :k]
            else:
                parcial = np.broadcast_to(np.arange(len(X_train)), dist_bloque.shape).copy()
            dist_parcial = np.take_along_axis(dist_bloque, parcial, axis=1)
            orden = np.argsort(dist_parcial, axis=1)
            idx_out[inicio:fin] = np.take_along_axis(parcial, orden, axis=1)
            dist_out[inicio:fin] = np.take_along_axis(dist_parcial, orden, axis=1)

        return dist_out, idx_out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Calcula las proporciones de voto por clase para cada muestra."""
        _, y_train, classes = self._verificar_ajustado()
        _, indices = self.kneighbors(X)
        etiquetas_vecinos = y_train[indices]
        conteos = np.column_stack(
            [np.sum(etiquetas_vecinos == clase, axis=1) for clase in classes]
        )
        return conteos / float(self.k)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice la clase mayoritaria entre los k vecinos más cercanos."""
        _, _, classes = self._verificar_ajustado()
        probas = self.predict_proba(X)
        return classes[np.argmax(probas, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Devuelve la exactitud (accuracy) sobre el conjunto dado."""
        pred = self.predict(X)
        return float(np.mean(pred == np.asarray(y)))


def comparar_distancias(
    k: int = 9,
    n_samples: int = 600,
    noise: float = 0.28,
    p_minkowski: float = 3.0,
    random_state: int = 42,
    ruta_grafica: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compara Euclidiana, Manhattan y Minkowski sobre ``make_moons``."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )

    escalador = StandardScaler()
    X_train_esc = escalador.fit_transform(X_train)
    X_test_esc = escalador.transform(X_test)

    configuraciones = [
        ("Euclidiana (L2)", "euclidean", 2.0),
        ("Manhattan (L1)", "manhattan", 1.0),
        (f"Minkowski (p={p_minkowski:g})", "minkowski", p_minkowski),
    ]

    registros: list[dict[str, Any]] = []
    detalles: dict[str, dict[str, Any]] = {}

    for nombre, metrica, p_val in configuraciones:
        modelo = KNNManual(k=k, metrica=metrica, p=p_val)
        modelo.fit(X_train_esc, y_train)
        y_pred = modelo.predict(X_test_esc)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="binary")
        cm = confusion_matrix(y_test, y_pred)

        registros.append(
            {
                "distancia": nombre,
                "metrica": metrica,
                "p": p_val,
                "k": k,
                "accuracy_train": modelo.score(X_train_esc, y_train),
                "accuracy_test": acc,
                "f1_test": f1,
            }
        )
        detalles[nombre] = {
            "modelo": modelo,
            "y_pred": y_pred,
            "confusion_matrix": cm,
            "accuracy": acc,
            "f1": f1,
        }

    tabla = pd.DataFrame(registros)

    if ruta_grafica is not None:
        _graficar_comparacion(
            X_train=X_train_esc,
            X_test=X_test_esc,
            y_test=y_test,
            configuraciones=configuraciones,
            detalles=detalles,
            k=k,
            noise=noise,
            ruta_grafica=Path(ruta_grafica),
        )

    return tabla, detalles


def _graficar_comparacion(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    configuraciones: list[tuple[str, str, float]],
    detalles: dict[str, dict[str, Any]],
    k: int,
    noise: float,
    ruta_grafica: Path,
) -> None:
    """Genera regiones de decisión y matrices de confusión comparativas."""
    todos = np.vstack([X_train, X_test])
    x_min, x_max = todos[:, 0].min() - 0.5, todos[:, 0].max() + 0.5
    y_min, y_max = todos[:, 1].min() - 0.5, todos[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 180),
        np.linspace(y_min, y_max, 180),
    )
    malla = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(2, len(configuraciones), figsize=(16, 9))

    for col, (nombre, _, _) in enumerate(configuraciones):
        info = detalles[nombre]
        modelo: KNNManual = info["modelo"]
        y_pred = info["y_pred"]

        ax_reg = axes[0, col]
        regiones = modelo.predict(malla).reshape(xx.shape)
        ax_reg.contourf(xx, yy, regiones, levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.25)

        for clase, color in [(0, "tab:blue"), (1, "tab:red")]:
            mask = y_test == clase
            ax_reg.scatter(
                X_test[mask, 0],
                X_test[mask, 1],
                c=color,
                s=26,
                edgecolors="white",
                linewidths=0.5,
                label=f"Clase {clase}",
            )

        errores = y_pred != y_test
        if np.any(errores):
            ax_reg.scatter(
                X_test[errores, 0],
                X_test[errores, 1],
                marker="x",
                c="black",
                s=55,
                label="Error",
            )

        ax_reg.set_title(
            f"{nombre}\nAcc = {info['accuracy']:.3f} | F1 = {info['f1']:.3f}",
            fontsize=11,
        )
        ax_reg.set_xlabel("x1 (escalada)")
        ax_reg.set_ylabel("x2 (escalada)")
        ax_reg.legend(loc="upper right", fontsize=8)
        ax_reg.grid(alpha=0.2)

        ax_cm = axes[1, col]
        disp = ConfusionMatrixDisplay(
            confusion_matrix=info["confusion_matrix"],
            display_labels=["Clase 0", "Clase 1"],
        )
        disp.plot(ax=ax_cm, cmap="Blues", colorbar=False)
        ax_cm.set_title(f"Matriz de confusión - {nombre}", fontsize=10)

    fig.suptitle(
        f"Comparación K-NN Manual (k={k}, make_moons noise={noise})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    ruta_grafica.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_grafica, dpi=150)
    plt.close(fig)


def main() -> None:
    """Ejecuta la comparación de distancias y guarda la gráfica resultante."""
    ruta_salida = Path(__file__).resolve().parent / "knn_manual_comparacion.png"
    tabla, detalles = comparar_distancias(
        k=9,
        n_samples=600,
        noise=0.28,
        p_minkowski=3.0,
        random_state=42,
        ruta_grafica=ruta_salida,
    )

    print("=== Comparación K-NN Manual (NumPy puro) ===")
    print(tabla.round(4).to_string(index=False))
    for nombre, info in detalles.items():
        print(f"\nMatriz de confusión [{nombre}]:")
        print(info["confusion_matrix"])
    print(f"\nGráfica guardada en: {ruta_salida}")


if __name__ == "__main__":
    main()
