"""
Lecture du jeu SROIE (Kaggle) et cache du texte OCR.

Structure attendue d'un split (ex. "archive (4)/train") :
    img/        X00016469612.jpg ...
    entities/   X00016469612.txt   -> JSON {"company", "date", "address", "total"}
(box/ contient les boîtes de texte annotées : non utilisé, car le cahier des charges
 impose d'extraire nous-mêmes le texte avec Tesseract.)

Fonctionne aussi avec l'échantillon fourni (data/sroie_sample : img/ + key/*.json).

Le texte OCR (phases 1 + 2) de chaque ticket est enregistré dans outputs/ocr_cache/
pour ne pas relancer Tesseract à chaque entraînement / évaluation.
"""
import json
import re
from pathlib import Path

from pipeline.phase1_pretraitement import pretraiter
from pipeline.phase2_extraction import extraire_texte_pages

EXTENSIONS_IMAGES = {".jpg", ".jpeg", ".png"}


def lister_tickets(dossier_split):
    """Renvoie la liste des (chemin_image, vérité_terrain dict) d'un split."""
    dossier = Path(dossier_split)
    dossier_img = dossier / "img"
    dossier_verite = next((dossier / d for d in ("entities", "key") if (dossier / d).is_dir()), None)
    if not dossier_img.is_dir() or dossier_verite is None:
        raise FileNotFoundError(f"{dossier} doit contenir img/ et entities/ (ou key/)")

    tickets = []
    for img in sorted(p for p in dossier_img.iterdir() if p.suffix.lower() in EXTENSIONS_IMAGES):
        fichier = next((dossier_verite / f"{img.stem}{ext}" for ext in (".txt", ".json")
                        if (dossier_verite / f"{img.stem}{ext}").exists()), None)
        if fichier:
            tickets.append((img, json.loads(fichier.read_text(encoding="utf-8", errors="ignore"))))
    return tickets


def texte_ocr(img, dossier_cache=None, deskew=False):
    """Phases 1 + 2 sur une image, avec cache disque du texte brut."""
    if dossier_cache:
        cache = Path(dossier_cache) / f"{img.stem}{'_deskew' if deskew else ''}.txt"
        if cache.exists():
            return cache.read_text(encoding="utf-8")
    texte = extraire_texte_pages(pretraiter(img, corriger=deskew))
    if dossier_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(texte, encoding="utf-8")
    return texte


def dossier_cache_pour(dossier_split):
    """outputs/ocr_cache/<nom du split>, ex. outputs/ocr_cache/train"""
    return Path("outputs") / "ocr_cache" / Path(dossier_split).name


# --- Normalisation de la vérité terrain (formats variés dans SROIE) ---------------
def normaliser_total(valeur):
    """'$8.20' -> '8.20' ; 'RM 1,234.50' -> '1234.50'."""
    if not valeur:
        return None
    v = re.sub(r"[^\d.,]", "", str(valeur)).replace(",", "")
    try:
        return f"{float(v):.2f}"
    except ValueError:
        return None


def normaliser_date(valeur):
    """'25-12-18', '05 MAR 2018', '2018-01-05' -> 'JJ/MM/AAAA'."""
    from pipeline.phase3_apprentissage import candidats_date
    cands = candidats_date(str(valeur)) if valeur else []
    return cands[0][2] if cands else None
