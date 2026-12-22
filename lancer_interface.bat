@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
title Interface OCR - Sujet 4

if not exist ".venv\Scripts\python.exe" (
    echo [Installation] Creation de l'environnement Python dans .venv ...
    python -m venv .venv
    if errorlevel 1 ( echo ERREUR : Python introuvable. Lancez d'abord installer.bat & pause & exit /b 1 )
)
if not exist ".venv\installe_v2.ok" (
    echo [Installation] Bibliotheques Python dans .venv ^(Streamlit inclus^) ...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt -q
    if errorlevel 1 ( echo ERREUR pendant pip install & pause & exit /b 1 )
    echo ok> ".venv\installe_v2.ok"
)
echo.
echo Interface : http://localhost:8501   (Ctrl+C pour arreter)
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
pause
