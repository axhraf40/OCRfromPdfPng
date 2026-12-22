@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  Installation - Projet OCR (Sujet 4)
echo ============================================

echo.
echo [1/3] Python...
where python >nul 2>&1
if errorlevel 1 (
    echo Python introuvable : installation via winget...
    winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
    set "PATH=%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%PATH%"
) else (
    echo Python deja installe.
)
python --version

echo.
echo [2/3] Tesseract OCR...
if exist "C:\Program Files\Tesseract-OCR\tesseract.exe" (
    echo Tesseract deja installe.
) else (
    echo Installation de Tesseract via winget - acceptez la fenetre Windows si elle apparait...
    winget install -e --id UB-Mannheim.TesseractOCR --silent --accept-package-agreements --accept-source-agreements
)

echo.
echo [3/3] Bibliotheques Python...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo.
echo ============ VERIFICATION ============
(
  echo Python:
  python --version
  echo Tesseract:
  if exist "C:\Program Files\Tesseract-OCR\tesseract.exe" ("C:\Program Files\Tesseract-OCR\tesseract.exe" --version) else (echo TESSERACT INTROUVABLE)
  echo Bibliotheques:
  python -c "import pymupdf, cv2, numpy, pytesseract; import pipeline.phase2_extraction; print('OK - tesseract', pytesseract.get_tesseract_version())"
) > install_log.txt 2>&1
type install_log.txt
echo.
echo Termine. Vous pouvez lancer : python main.py data\exemples
pause
