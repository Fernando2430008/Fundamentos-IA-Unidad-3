@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
for %%P in (
    "%~dp0.venv\Scripts\python.exe"
    "%~dp0..\.venv\Scripts\python.exe"
) do (
    if not defined PY_EXE if exist "%%~P" (
        "%%~P" -c "import numpy, pandas, matplotlib, sklearn, deap, requests, bs4, pytest" >nul 2>nul
        if not errorlevel 1 set "PY_EXE=%%~P"
    )
)

if not defined PY_EXE (
    echo Configurando entorno virtual .venv para Unidad 3...
    if not exist ".venv\Scripts\python.exe" (
        python -m venv .venv
        if errorlevel 1 goto error
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto error
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
)

:menu
cls
echo ============================================================
echo   Fundamentos de IA - Unidad 3 (Lanzador Principal)
echo ============================================================
echo   [1] 01 - FHCP Challenge (Demo 6 metaheuristicas)
echo   [2] 02 - Web Crawler Anime (Menu / prueba)
echo   [3] 03 - Aprendizaje Supervisado (K-NN, Arbol/RF, Perceptron, DEAP)
echo   [4] Ejecutar todas las pruebas (pytest)
echo   [0] Salir
echo ============================================================
set /p op=Elige una opcion: 

if "%op%"=="1" (
    call "%~dp001-fhcp-challenge\iniciar.bat"
    goto menu
)
if "%op%"=="2" (
    call "%~dp002-crawler-anime\iniciar.bat"
    goto menu
)
if "%op%"=="3" (
    call "%~dp003-aprendizaje-supervisado\iniciar.bat"
    goto menu
)
if "%op%"=="4" (
    "%PY_EXE%" -m pytest -v
    pause
    goto menu
)
if "%op%"=="0" exit /b 0
goto menu

:error
echo.
echo No se pudo preparar el entorno de Unidad 3.
pause
exit /b 1
