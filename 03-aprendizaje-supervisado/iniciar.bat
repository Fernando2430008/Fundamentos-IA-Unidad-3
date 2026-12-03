@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
for %%P in (
    "%~dp0.venv\Scripts\python.exe"
    "%~dp0..\.venv\Scripts\python.exe"
    "%~dp0..\..\.venv\Scripts\python.exe"
) do (
    if not defined PY_EXE if exist "%%~P" (
        "%%~P" -c "import numpy, pandas, matplotlib, sklearn, deap" >nul 2>nul
        if not errorlevel 1 set "PY_EXE=%%~P"
    )
)
if not defined PY_EXE set "PY_EXE=python"

:menu
cls
echo ============================================================
echo   03 - Aprendizaje Automatico Supervisado
echo ============================================================
echo   [1] K-NN Manual desde cero (Euclidiana, Manhattan, Minkowski)
echo   [2] Arbol de Decision y Random Forest (tree_clasificator.py)
echo   [3] Perceptron desde cero + limite XOR
echo   [4] Ajuste de hiperparametros (GridSearchCV vs DEAP)
echo   [5] Experimento k-NN scikit-learn (knn_colab.py)
echo   [6] Ejecutar todos los scripts y pruebas (pytest)
echo   [0] Salir
echo ============================================================
set /p op=Elige una opcion: 

if "%op%"=="1" "%PY_EXE%" knn_manual.py
if "%op%"=="2" "%PY_EXE%" tree_clasificator.py
if "%op%"=="3" "%PY_EXE%" perceptron_desde_cero.py
if "%op%"=="4" "%PY_EXE%" hyperparameter.py
if "%op%"=="5" "%PY_EXE%" knn_colab.py --no-show
if "%op%"=="6" (
    "%PY_EXE%" knn_manual.py
    "%PY_EXE%" tree_clasificator.py
    "%PY_EXE%" perceptron_desde_cero.py
    "%PY_EXE%" hyperparameter.py
    "%PY_EXE%" knn_colab.py --no-show
    "%PY_EXE%" -m pytest tests -v
)
if "%op%"=="0" exit /b 0
echo.
pause
goto menu
