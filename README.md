# Fundamentos de Inteligencia Artificial — Unidad 3

Repositorio de la **Unidad 3: Metaheurísticas Aplicadas y Aprendizaje Automático Supervisado**. Reúne tres proyectos modulares con código reproducible, análisis, gráficas generadas automáticamente y pruebas automáticas con `pytest`.

## Estructura del repositorio

```text
Fundamentos-IA-Unidad-3/
├── 01-fhcp-challenge/             # Metaheurísticas aplicadas al problema de ciclo hamiltoniano (FHCP)
│   ├── analisis/                  # Tablas CSV, figuras comparativas y script de análisis
│   ├── codigo/                    # ACO, ABC, DE, GA, PSO, SA, verificador FHCP y pruebas
│   ├── datos_fhcp/                # Instancias .hcp y huellas SHA-256
│   ├── Informe_FHCP.docx          # Informe técnico completo
│   └── README.md
├── 02-crawler-anime/              # Web crawler dirigido sobre JKAnime con cola FIFO y robots.txt
│   ├── datos/                     # Dataset CSV recopilado, estado y reporte JSON
│   ├── tests/                     # Pruebas unitarias sin conexión a Internet
│   ├── crawler.py
│   └── README.md
├── 03-aprendizaje-supervisado/    # Clasificación supervisada, ajuste evolutivo e implementaciones desde cero
│   ├── tests/                     # Suite pytest para K-NN manual, Árbol/RF y Perceptrón
│   ├── knn_manual.py              # K-NN desde cero con NumPy (Euclidiana, Manhattan, Minkowski)
│   ├── tree_clasificator.py       # Flujo Árbol de Decisión vs Random Forest con CV e importancias
│   ├── perceptron_desde_cero.py   # Perceptrón binario con NumPy + prueba de limitación XOR
│   ├── knn_colab.py               # Experimento k-NN en scikit-learn sobre make_moons
│   ├── knn_colab.ipynb            # Notebook equivalente del experimento k-NN
│   ├── hyperparameter.py          # Búsqueda en malla vs búsqueda genética (DEAP) para AdaBoost
│   └── simple-eda-decision-tree-classification.ipynb
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## Inicio rápido en Windows (`iniciar.bat`)

Haz doble clic en **`iniciar.bat`** en la raíz de `Fundamentos-IA-Unidad-3/` (o en `01-fhcp-challenge/`, `02-crawler-anime/`, `03-aprendizaje-supervisado/`) para ejecutar cualquiera de los proyectos o sus pruebas desde un menú interactivo sin necesidad de recordar comandos.

## Instalación del entorno

Desde la raíz del repositorio (`Fundamentos-IA-Unidad-3/`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Si ya utilizas un entorno virtual existente, asegúrate de instalar las dependencias listadas en `requirements.txt`.)*

---

## Proyectos incluidos

### 1. `01-fhcp-challenge/` — Metaheurísticas en el FHCP Challenge
Implementa y evalúa seis metaheurísticas (`ACO`, `ABC`, `DE`, `GA`, `PSO`, `SA`) sobre instancias del *Flinders Hamiltonian Cycle Project*, junto con lector `.hcp`, verificador exacto de ciclos hamiltonianos y análisis de resultados.

- **Ejecución de demostración rápida:**
  ```powershell
  cd 01-fhcp-challenge/codigo
  python experimento.py demo --salida resultados_demo
  ```
- **Pruebas unitarias:**
  ```powershell
  pytest 01-fhcp-challenge/codigo -v
  ```

### 2. `02-crawler-anime/` — Web Crawler de JKAnime
Crawler basado en búsqueda dirigida con cola FIFO, respeto a `robots.txt`, presupuesto de peticiones HTTP, reintentos y persistencia incremental de estado para recopilar `titulo`, `resumen` y `genero`.

- **Ejecución de prueba corta (3 registros):**
  ```powershell
  cd 02-crawler-anime
  python crawler.py --url https://jkanime.net/ --limite 3 --salida datos/prueba.csv
  ```
- **Pruebas unitarias (sin conexión):**
  ```powershell
  pytest 02-crawler-anime/tests -v
  ```

### 3. `03-aprendizaje-supervisado/` — Aprendizaje Automático Supervisado
Combina implementaciones desde cero con NumPy, experimentos comparativos con `scikit-learn` y ajuste evolutivo de hiperparámetros con `DEAP`.

1. **K-NN desde cero (`knn_manual.py`):**
   - Implementa `KNNManual` con distancias **Euclidiana**, **Manhattan** y **Minkowski** sin usar `sklearn.neighbors`.
   - Evalúa sobre `make_moons` con solapamiento, reportando accuracy, F1 y matriz de confusión, y guarda `knn_manual_comparacion.png`.
   ```powershell
   python 03-aprendizaje-supervisado/knn_manual.py
   ```

2. **Árbol de Decisión y Random Forest (`tree_clasificator.py`):**
   - Compara `DecisionTreeClassifier` y `RandomForestClassifier` en el dataset `breast_cancer` variando `max_depth` con validación cruzada estratificada de 5 particiones.
   - Genera `tree_desempeno_importancias.png` y `tree_estructura_arbol.png`.
   ```powershell
   python 03-aprendizaje-supervisado/tree_clasificator.py
   ```

3. **Perceptrón desde cero (`perceptron_desde_cero.py`):**
   - Implementa `PerceptronManual` con NumPy registrando pesos, sesgo y errores por época.
   - Compara la convergencia en un conjunto linealmente separable frente a la limitación en **XOR**, generando `perceptron_resultados.png`.
   ```powershell
   python 03-aprendizaje-supervisado/perceptron_desde_cero.py
   ```

4. **Material complementario integrado:**
   - `knn_colab.py` / `knn_colab.ipynb` (con `resultados_knn.csv`, `experimentos_knn.png` y `matriz_confusion_knn.png`).
   - `hyperparameter.py` (comparación de `GridSearchCV` y optimización genética directa con `DEAP` sobre `Wine` y `AdaBoostClassifier`).
   - `simple-eda-decision-tree-classification.ipynb`.

---

## Verificación integral con `pytest`

Para ejecutar **todas las pruebas de las tres carpetas** desde la raíz del repositorio:

```powershell
pytest -v
```

O de manera individual por proyecto:

```powershell
pytest 01-fhcp-challenge/codigo -v
pytest 02-crawler-anime/tests -v
pytest 03-aprendizaje-supervisado/tests -v
```
