"""
PHASE 2 — Extraction de Caractéristiques (Feature Extraction)

Exigence du cahier des charges :
  « Extraction de tout le bloc de texte brut à l'aide de Tesseract OCR
    s'exécutant sur CPU. »
"""
import os
import shutil

import cv2
import pytesseract

# Sous Windows, Tesseract n'est souvent pas dans le PATH : on cherche l'emplacement par défaut.
_CHEMINS_WINDOWS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]
if not shutil.which("tesseract"):
    for c in _CHEMINS_WINDOWS:
        if os.path.exists(c):
            pytesseract.pytesseract.tesseract_cmd = c
            break

# --oem 1 : moteur LSTM de Tesseract (CPU)
# --psm 6 : la page est traitée comme un bloc de texte uniforme (adapté aux tickets)
CONFIG_TESSERACT = "--oem 1 --psm 6"


def extraire_texte(img, langue="eng"):
    """Renvoie tout le texte brut reconnu par Tesseract dans une image."""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Tesseract attend du RGB
    return pytesseract.image_to_string(rgb, lang=langue, config=CONFIG_TESSERACT)


def extraire_texte_pages(images, langue="eng"):
    """Applique l'OCR à toutes les pages et concatène le texte brut."""
    return "\n".join(extraire_texte(img, langue) for img in images)
