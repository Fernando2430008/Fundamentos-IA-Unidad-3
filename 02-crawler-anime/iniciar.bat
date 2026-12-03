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
        "%%~P" -c "import requests, bs4" >nul 2>nul
        if not errorlevel 1 set "PY_EXE=%%~P"
    )
)

if not defined PY_EXE (
    echo Configurando entorno local en .venv...
    python -m venv .venv
    if errorlevel 1 goto error
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto error
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
)

:menu
cls
echo ============================================================
echo   02 - Web Crawler de JKAnime
echo ============================================================
echo   [1] Prueba corta (3 registros en datos\prueba.csv)
echo   [2] Recopilacion completa (hasta 500 registros en datos\animes.csv)
echo   [3] Ejecutar pruebas unitarias sin conexion (pytest)
echo   [0] Salir
echo ============================================================
set /p op=Elige una opcion: 

if "%op%"=="1" (
    "%PY_EXE%" crawler.py --url https://jkanime.net/ --limite 3 --salida datos/prueba.csv
    pause
    goto menu
)
if "%op%"=="2" (
    "%PY_EXE%" crawler.py --url https://jkanime.net/ --limite 500
    pause
    goto menu
)
if "%op%"=="3" (
    "%PY_EXE%" -m pytest tests -v
    pause
    goto menu
)
if "%op%"=="0" exit /b 0
goto menu

:error
echo.
echo No se pudo preparar el entorno de 02-crawler-anime.
pause
exit /b 1
