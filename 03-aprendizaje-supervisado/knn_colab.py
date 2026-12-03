# %% [markdown]
# # Clasificación con k-NN y datos artificiales
# **Objetivo:** estudiar cómo cambian las predicciones al variar el número de
# vecinos y el ruido de los datos. Se generan 600 puntos de dos clases en forma
# de medias lunas. Las variables x1 y x2 son coordenadas artificiales.
#
# k-NN asigna a un punto la clase más frecuente entre sus k vecinos más cercanos.
# En este proyecto se usa distancia euclidiana y voto uniforme.
#
# **En Colab:** ejecuta las celdas en orden. Si faltan dependencias, ejecuta
# `%pip install scikit-learn numpy pandas matplotlib` en una celda independiente.

# %%
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay

_PARSER = argparse.ArgumentParser(add_help=False)
_PARSER.add_argument("--no-show", action="store_true")
_ARGS, _ = _PARSER.parse_known_args(sys.argv[1:])
_DIR_SALIDA = Path(__file__).resolve().parent
_MOSTRAR_GRAFICAS = (not _ARGS.no_show) and (matplotlib.get_backend().lower() != "agg")

SEMILLA = 42
VALORES_K = [1, 3, 5, 9, 15, 25, 41]
NIVELES_RUIDO = [0.10, 0.25, 0.40]
print("Versión de scikit-learn:", sklearn.__version__)

# %% [markdown]
# ## Experimentos y elección de k
# Se reserva el 25 % de los datos para la prueba final y se usa el 75 % restante
# para seleccionar k mediante validación cruzada estratificada de 5 particiones.
# Cada candidato se entrena cinco veces, utilizando distintas partes como
# validación. La exactitud media de validación determina el k elegido.
#
# `StandardScaler` centra cada variable y ajusta su escala. Al incluirlo dentro
# de `Pipeline`, se aprende solamente con los datos de entrenamiento de cada
# partición; así se evita usar información de validación o prueba al escalar.
# Cada experimento selecciona su propio k. No se elige el nivel de ruido usando
# el resultado de prueba. `random_state` permite repetir la generación y división.

# %%
resultados, experimentos, curvas = [], {}, []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

for ruido in NIVELES_RUIDO:
    X, y = make_moons(n_samples=600, noise=ruido, random_state=SEMILLA)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEMILLA
    )
    modelo = Pipeline([
        ("escala", StandardScaler()),
        ("knn", KNeighborsClassifier(weights="uniform", metric="euclidean")),
    ])
    busqueda = GridSearchCV(
        modelo, {"knn__n_neighbors": VALORES_K}, scoring="accuracy",
        cv=cv, return_train_score=True, n_jobs=1
    )
    busqueda.fit(X_train, y_train)
    mejor = busqueda.best_estimator_  # Ya reajustado con todo X_train.
    pred = mejor.predict(X_test)
    resultados.append({
        "ruido": ruido,
        "mejor_k": busqueda.best_params_["knn__n_neighbors"],
        "exactitud_train": mejor.score(X_train, y_train),
        "exactitud_cv": busqueda.best_score_,
        "exactitud_test": accuracy_score(y_test, pred),
        "f1_test": f1_score(y_test, pred),
    })
    curva = pd.DataFrame(busqueda.cv_results_)
    curva["ruido"] = ruido
    curvas.append(curva)
    experimentos[ruido] = (mejor, X_train, X_test, y_train, y_test)

tabla = pd.DataFrame(resultados)
print("\nComparación de experimentos (exactitud y F1 entre 0 y 1):")
print(tabla.round(4).to_string(index=False))
tabla.to_csv(_DIR_SALIDA / "resultados_knn.csv", index=False)

# %% [markdown]
# ## Gráficas para interpretar el modelo
# La primera fila muestra la exactitud media de entrenamiento y validación para
# cada k. La banda representa ± una desviación estándar entre particiones de
# validación; no es un intervalo de confianza.
# La segunda fila muestra las regiones que predice el modelo elegido y los
# puntos de prueba. Las cruces negras señalan predicciones incorrectas.
# El color de fondo es una clase predicha, no una medida de confianza.

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for i, ruido in enumerate(NIVELES_RUIDO):
    curva = curvas[i].sort_values("param_knn__n_neighbors")
    ks = curva["param_knn__n_neighbors"].to_numpy(dtype=int)
    media = curva["mean_test_score"].to_numpy()
    desv = curva["std_test_score"].to_numpy()
    ax = axes[0, i]
    ax.plot(ks, curva["mean_train_score"], "o--", label="Entrenamiento CV")
    ax.plot(ks, media, "o-", label="Validación CV")
    ax.fill_between(ks, media - desv, media + desv, alpha=0.15)
    ax.set(title=f"Ruido = {ruido}", xlabel="Número de vecinos (k)",
           ylabel="Exactitud", ylim=(0.4, 1.03))
    ax.legend()
    ax.grid(alpha=0.2)

    mejor, X_train, X_test, y_train, y_test = experimentos[ruido]
    limites = np.vstack([X_train, X_test])
    xx, yy = np.meshgrid(
        np.linspace(limites[:, 0].min() - 0.4, limites[:, 0].max() + 0.4, 180),
        np.linspace(limites[:, 1].min() - 0.4, limites[:, 1].max() + 0.4, 180)
    )
    regiones = mejor.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax = axes[1, i]
    ax.contourf(xx, yy, regiones, levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.25)
    for clase, color in [(0, "tab:blue"), (1, "tab:red")]:
        puntos = X_test[y_test == clase]
        ax.scatter(puntos[:, 0], puntos[:, 1], color=color, s=22,
                   edgecolors="white", linewidths=0.4, label=f"Clase real {clase}")
    errores = mejor.predict(X_test) != y_test
    ax.scatter(X_test[errores, 0], X_test[errores, 1], marker="x",
               color="black", s=55, label="Error")
    k = mejor.named_steps["knn"].n_neighbors
    ax.set(title=f"Frontera de decisión: k = {k}", xlabel="x1", ylabel="x2")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(_DIR_SALIDA / "experimentos_knn.png", dpi=150)
if _MOSTRAR_GRAFICAS:
    plt.show()
else:
    plt.close(fig)

# %% [markdown]
# ## Evaluación detallada y predicción de un punto nuevo
# Se analiza el escenario intermedio (ruido 0.25), elegido de antemano.
# En la matriz, las filas son las clases reales y las columnas las predicciones.
# La diagonal cuenta los aciertos; las otras posiciones cuentan los errores.
# El punto nuevo es un ejemplo sin etiqueta conocida, por lo que no se utiliza
# para calcular exactitud. Su probabilidad estimada es la proporción de votos
# de los vecinos y no garantiza que la predicción sea correcta.

# %%
mejor, X_train, X_test, y_train, y_test = experimentos[0.25]
pred = mejor.predict(X_test)
print("\nReporte de clasificación para ruido 0.25:")
print(classification_report(y_test, pred, target_names=["Clase 0", "Clase 1"], digits=3))
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["Clase 0", "Clase 1"], cmap="Blues"
)
plt.title("Matriz de confusión: datos de prueba, ruido 0.25")
plt.tight_layout()
plt.savefig(_DIR_SALIDA / "matriz_confusion_knn.png", dpi=150)
if _MOSTRAR_GRAFICAS:
    plt.show()
else:
    plt.close()

nuevo = np.array([[0.5, 0.2]])
print("Punto nuevo:", nuevo[0])
print("Clase predicha:", mejor.predict(nuevo)[0])
print("Clases:", mejor.classes_)
print("Proporción de votos por clase:", mejor.predict_proba(nuevo)[0].round(3))
# Se buscan vecinos en el mismo espacio escalado que utiliza el clasificador.
distancias, indices = mejor.named_steps["knn"].kneighbors(
    mejor.named_steps["escala"].transform(nuevo)
)
vecinos = pd.DataFrame(X_train[indices[0]], columns=["x1", "x2"])
vecinos["clase"] = y_train[indices[0]]
vecinos["distancia_escalada"] = distancias[0]
print("\nVecinos usados para votar:")
print(vecinos.round(4).to_string(index=False))

# %% [markdown]
# ## Preguntas para redactar las conclusiones
# 1. ¿Qué k obtuvo mayor exactitud de validación en cada escenario?
# 2. ¿Qué diferencia hay entre entrenamiento y validación cuando k = 1?
# 3. ¿Cómo cambian los errores y las fronteras cuando aumenta el ruido?
# 4. ¿Por qué el mejor k puede cambiar entre escenarios?
# 5. ¿Coincide la clase del punto nuevo con la mayoría de sus vecinos?
#
# **Métricas:** exactitud = aciertos / total; precisión = proporción de aciertos
# entre predicciones de una clase; recall = proporción de ejemplos de una clase
# detectados; F1 = media armónica de precisión y recall. En la tabla se calcula
# F1 tomando la clase 1 como positiva; el reporte incluye ambas clases.
#
# **Alcance:** son datos sintéticos y una semilla por escenario. Los resultados
# ilustran el algoritmo, pero no demuestran su rendimiento en un problema real
# ni permiten concluir que un k sea siempre el mejor. Para estudiar estabilidad,
# repite el procedimiento completo con varias semillas y resume su variación.
#
# **Referencias:**
# - https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html
# - https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
# - https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
# - https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
