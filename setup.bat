@echo off
REM ============================================================
REM setup.bat — Instalacion rapida en Windows
REM Doble clic o ejecutar desde CMD:  setup.bat
REM ============================================================

echo.
echo ╔══════════════════════════════════════════════════════╗
echo ║   Monitor de Rendimiento — Instalacion (Windows)    ║
echo ╚══════════════════════════════════════════════════════╝
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python no encontrado. Descarga: https://python.org/downloads
    pause & exit /b 1
)

python --version

if not exist venv (
    echo Creando entorno virtual...
    python -m venv venv
)

call venv\Scripts\activate.bat

echo Instalando dependencias...
pip install --upgrade pip -q
pip install -r requirements.txt -q

if not exist reports\plots mkdir reports\plots
if not exist logs mkdir logs

echo.
echo ══════════════════════════════════════════════════════
echo   Instalacion completada.
echo.
echo   Ejecutar:
echo     venv\Scripts\activate
echo     python main.py
echo ══════════════════════════════════════════════════════
echo.
pause
