@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
title Projet OCR - Sujet 4

rem ===== 1. Environnement Python dans le dossier du projet (.venv) =====
if not exist ".venv\Scripts\python.exe" (
    echo [Installation] Creation de l'environnement Python dans .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo ERREUR : Python introuvable. Lancez d'abord installer.bat
        pause & exit /b 1
    )
)
if not exist ".venv\installe_v2.ok" (
    echo [Installation] Bibliotheques Python dans .venv ...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt -q
    if errorlevel 1 ( echo ERREUR pendant pip install & pause & exit /b 1 )
    echo ok> ".venv\installe_v2.ok"
)
set PY=".venv\Scripts\python.exe"

rem ===== 2. Tesseract OCR =====
if not exist "C:\Program Files\Tesseract-OCR\tesseract.exe" (
    where tesseract >nul 2>&1
    if errorlevel 1 (
        echo [Installation] Tesseract OCR ...
        winget install -e --id UB-Mannheim.TesseractOCR --silent --accept-package-agreements --accept-source-agreements
    )
)
%PY% -c "import pymupdf, cv2, numpy, pytesseract, pipeline.phase2_extraction; print('Environnement OK - Tesseract', pytesseract.get_tesseract_version())"
if errorlevel 1 ( echo ERREUR : verifiez l'installation de Tesseract & pause & exit /b 1 )

rem ===== 3. Menu de demonstration =====
:menu
echo.
echo ==========================================================
echo   Extraction d'informations par OCR (Sujet 4) - DEMO
echo ==========================================================
echo   1. Extraire Date / Total / N facture des fichiers d'exemple
echo   2. Ticket incline : sans puis avec correction (--deskew)
echo   3. Phase 3 : entrainer le modele regex (split train)
echo   4. Evaluer sur le split test (146 tickets)
echo   5. Traiter un fichier de mon choix (image ou PDF)
echo   6. Ouvrir l'interface web (Streamlit)
echo   7. Quitter
echo.
set /p choix=Votre choix : 
if "%choix%"=="1" %PY% main.py data\exemples & goto menu
if "%choix%"=="2" %PY% main.py data\exemples\ticket_incline.jpg & %PY% main.py data\exemples\ticket_incline.jpg --deskew & goto menu
if "%choix%"=="3" %PY% train.py --dossier "archive (4)/train" & goto menu
if "%choix%"=="4" %PY% evaluate.py --dossier "archive (4)/test" & goto menu
if "%choix%"=="5" goto fichier
if "%choix%"=="6" %PY% -m streamlit run app.py --server.port 8501 & goto menu
if "%choix%"=="7" exit /b 0
goto menu

:fichier
set /p chemin=Chemin du fichier (glisser-deposer ici) : 
%PY% main.py %chemin% --texte
goto menu
