"""Flujo completo de clasificación con Árbol de Decisión y Random Forest.

Evalúa distintas profundidades máximas mediante validación cruzada
estratificada, compara Árbol de Decisión frente a Random Forest, analiza la
importancia de características y genera gráficas de desempeño y estructura.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

PROFUNDIDADES_DEFECTO: list[int | None] = [1, 2, 3, 4, 5, 6, 8, 10, None]


def cargar_dataset_tabular(
    nombre: str = "breast_cancer",
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Carga un dataset tabular integrado de scikit-learn."""
    clave = nombre.strip().lower()
    if clave == "breast_cancer":
        datos = load_breast_cancer()
    elif clave == "wine":
        datos = load_wine()
    else:
        raise ValueError("Dataset no soportado. Elige 'breast_cancer' o 'wine'.")
    return (
        datos.data,
        datos.target,
        list(datos.feature_names),
        list(datos.target_names),
    )


def evaluar_profundidades(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    profundidades: list[int | None] | None = None,
    cv_splits: int = 5,
    n_estimators: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compara DecisionTreeClassifier y RandomForestClassifier por profundidad."""
    lista_prof = PROFUNDIDADES_DEFECTO if profundidades is None else profundidades
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    filas: list[dict[str, Any]] = []

    for prof in lista_prof:
        etiqueta_prof = "Sin límite" if prof is None else str(prof)
        modelos = [
            (
                "Árbol de Decisión",
                DecisionTreeClassifier(max_depth=prof, random_state=random_state),
            ),
            (
                "Random Forest",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=prof,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]

        for nombre_modelo, estimador in modelos:
            scores_cv = cross_val_score(
                estimador, X_train, y_train, cv=cv, scoring="accuracy"
            )
            estimador.fit(X_train, y_train)
            pred_train = estimador.predict(X_train)
            pred_test = estimador.predict(X_test)
            filas.append(
                {
                    "modelo": nombre_modelo,
                    "max_depth": prof,
                    "depth_label": etiqueta_prof,
                    "train_accuracy": accuracy_score(y_train, pred_train),
                    "cv_accuracy_mean": float(np.mean(scores_cv)),
                    "cv_accuracy_std": float(np.std(scores_cv)),
                    "test_accuracy": accuracy_score(y_test, pred_test),
                    "test_f1_macro": f1_score(y_test, pred_test, average="macro"),
                }
            )

    return pd.DataFrame(filas)


def ejecutar_flujo_clasificacion(
    dataset: str = "breast_cancer",
    profundidades: list[int | None] | None = None,
    n_estimators: int = 100,
    cv_splits: int = 5,
    random_state: int = 42,
    ruta_desempeno: Path | str | None = None,
    ruta_arbol: Path | str | None = None,
) -> dict[str, Any]:
    """Ejecuta entrenamiento, selección por CV, importancias y generación de gráficas."""
    X, y, feature_names, target_names = cargar_dataset_tabular(dataset)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )

    tabla_prof = evaluar_profundidades(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        profundidades=profundidades,
        cv_splits=cv_splits,
        n_estimators=n_estimators,
        random_state=random_state,
    )

    mejor_dt_fila = (
        tabla_prof[tabla_prof["modelo"] == "Árbol de Decisión"]
        .sort_values("cv_accuracy_mean", ascending=False)
        .iloc[0]
    )
    mejor_rf_fila = (
        tabla_prof[tabla_prof["modelo"] == "Random Forest"]
        .sort_values("cv_accuracy_mean", ascending=False)
        .iloc[0]
    )

    depth_dt = (
        None if pd.isna(mejor_dt_fila["max_depth"]) else int(mejor_dt_fila["max_depth"])
    )
    depth_rf = (
        None if pd.isna(mejor_rf_fila["max_depth"]) else int(mejor_rf_fila["max_depth"])
    )

    mejor_dt = DecisionTreeClassifier(max_depth=depth_dt, random_state=random_state)
    mejor_rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=depth_rf,
        random_state=random_state,
        n_jobs=1,
    )
    mejor_dt.fit(X_train, y_train)
    mejor_rf.fit(X_train, y_train)

    pred_dt = mejor_dt.predict(X_test)
    pred_rf = mejor_rf.predict(X_test)

    importancias = (
        pd.DataFrame(
            {
                "caracteristica": feature_names,
                "importancia_dt": mejor_dt.feature_importances_,
                "importancia_rf": mejor_rf.feature_importances_,
            }
        )
        .sort_values("importancia_rf", ascending=False)
        .reset_index(drop=True)
    )

    if ruta_desempeno is not None:
        _graficar_desempeno_e_importancias(
            tabla_prof=tabla_prof,
            importancias=importancias,
            dataset=dataset,
            ruta_salida=Path(ruta_desempeno),
        )

    if ruta_arbol is not None:
        _graficar_estructura_arbol(
            arbol=mejor_dt,
            feature_names=feature_names,
            target_names=target_names,
            depth_dt=depth_dt,
            dataset=dataset,
            ruta_salida=Path(ruta_arbol),
        )

    return {
        "dataset": dataset,
        "feature_names": feature_names,
        "target_names": target_names,
        "tabla_profundidades": tabla_prof,
        "importancias": importancias,
        "mejor_dt": mejor_dt,
        "mejor_rf": mejor_rf,
        "mejor_depth_dt": depth_dt,
        "mejor_depth_rf": depth_rf,
        "cm_dt": confusion_matrix(y_test, pred_dt),
        "cm_rf": confusion_matrix(y_test, pred_rf),
        "reporte_dt": classification_report(
            y_test, pred_dt, target_names=target_names, digits=3
        ),
        "reporte_rf": classification_report(
            y_test, pred_rf, target_names=target_names, digits=3
        ),
        "test_acc_dt": accuracy_score(y_test, pred_dt),
        "test_acc_rf": accuracy_score(y_test, pred_rf),
    }


def _graficar_desempeno_e_importancias(
    tabla_prof: pd.DataFrame,
    importancias: pd.DataFrame,
    dataset: str,
    ruta_salida: Path,
) -> None:
    """Genera gráfica comparativa de profundidades (CV/Test) e importancias."""
    fig, (ax_perf, ax_imp) = plt.subplots(1, 2, figsize=(15, 6))

    sub_dt = tabla_prof[tabla_prof["modelo"] == "Árbol de Decisión"].reset_index(drop=True)
    sub_rf = tabla_prof[tabla_prof["modelo"] == "Random Forest"].reset_index(drop=True)
    x = np.arange(len(sub_dt))
    etiquetas = sub_dt["depth_label"].tolist()

    ax_perf.plot(x, sub_dt["train_accuracy"], "o--", color="tab:blue", alpha=0.5, label="Árbol - Train")
    ax_perf.plot(x, sub_dt["cv_accuracy_mean"], "o-", color="tab:blue", label="Árbol - CV")
    ax_perf.fill_between(
        x,
        sub_dt["cv_accuracy_mean"] - sub_dt["cv_accuracy_std"],
        sub_dt["cv_accuracy_mean"] + sub_dt["cv_accuracy_std"],
        color="tab:blue",
        alpha=0.12,
    )

    ax_perf.plot(x, sub_rf["train_accuracy"], "s--", color="tab:green", alpha=0.5, label="Random Forest - Train")
    ax_perf.plot(x, sub_rf["cv_accuracy_mean"], "s-", color="tab:green", label="Random Forest - CV")
    ax_perf.fill_between(
        x,
        sub_rf["cv_accuracy_mean"] - sub_rf["cv_accuracy_std"],
        sub_rf["cv_accuracy_mean"] + sub_rf["cv_accuracy_std"],
        color="tab:green",
        alpha=0.12,
    )

    ax_perf.set_xticks(x)
    ax_perf.set_xticklabels(etiquetas, rotation=20)
    ax_perf.set_xlabel("Profundidad máxima (max_depth)")
    ax_perf.set_ylabel("Exactitud (Accuracy)")
    ax_perf.set_title(f"Desempeño por profundidad ({dataset})")
    ax_perf.set_ylim(0.80, 1.02)
    ax_perf.grid(alpha=0.25)
    ax_perf.legend(fontsize=8)

    top_imp = importancias.head(10).iloc[::-1]
    y_pos = np.arange(len(top_imp))
    alto = 0.38
    ax_imp.barh(
        y_pos + alto / 2,
        top_imp["importancia_rf"],
        height=alto,
        color="tab:green",
        label="Random Forest",
    )
    ax_imp.barh(
        y_pos - alto / 2,
        top_imp["importancia_dt"],
        height=alto,
        color="tab:blue",
        label="Árbol de Decisión",
    )
    ax_imp.set_yticks(y_pos)
    ax_imp.set_yticklabels(top_imp["caracteristica"], fontsize=8)
    ax_imp.set_xlabel("Importancia Gini")
    ax_imp.set_title("Top 10 características más importantes")
    ax_imp.grid(axis="x", alpha=0.25)
    ax_imp.legend(fontsize=8)

    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)


def _graficar_estructura_arbol(
    arbol: DecisionTreeClassifier,
    feature_names: list[str],
    target_names: list[str],
    depth_dt: int | None,
    dataset: str,
    ruta_salida: Path,
) -> None:
    """Dibuja la estructura del mejor Árbol de Decisión."""
    fig, ax = plt.subplots(figsize=(18, 9))
    prof_visual = 3 if (depth_dt is None or depth_dt > 3) else depth_dt
    plot_tree(
        arbol,
        max_depth=prof_visual,
        feature_names=feature_names,
        class_names=target_names,
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    etiqueta_depth = "Sin límite" if depth_dt is None else str(depth_dt)
    ax.set_title(
        f"Estructura del Árbol de Decisión ({dataset}, max_depth={etiqueta_depth}, vista <= {prof_visual})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)


def main() -> None:
    """Ejecuta el flujo completo y guarda las gráficas en el directorio del script."""
    base_dir = Path(__file__).resolve().parent
    ruta_desempeno = base_dir / "tree_desempeno_importancias.png"
    ruta_arbol = base_dir / "tree_estructura_arbol.png"

    resultado = ejecutar_flujo_clasificacion(
        dataset="breast_cancer",
        ruta_desempeno=ruta_desempeno,
        ruta_arbol=ruta_arbol,
    )

    print("=== Comparación de profundidades (Árbol vs Random Forest) ===")
    cols = [
        "modelo",
        "depth_label",
        "train_accuracy",
        "cv_accuracy_mean",
        "cv_accuracy_std",
        "test_accuracy",
        "test_f1_macro",
    ]
    print(resultado["tabla_profundidades"][cols].round(4).to_string(index=False))

    print(
        f"\nMejor profundidad por CV -> Árbol: {resultado['mejor_depth_dt']} "
        f"(Test Acc={resultado['test_acc_dt']:.4f}) | "
        f"Random Forest: {resultado['mejor_depth_rf']} "
        f"(Test Acc={resultado['test_acc_rf']:.4f})"
    )
    print("\nReporte Árbol de Decisión en prueba:")
    print(resultado["reporte_dt"])
    print("Reporte Random Forest en prueba:")
    print(resultado["reporte_rf"])
    print("Top 5 características (Random Forest):")
    print(resultado["importancias"].head(5).round(4).to_string(index=False))
    print(f"\nGráficas guardadas en:\n- {ruta_desempeno}\n- {ruta_arbol}")


if __name__ == "__main__":
    main()
