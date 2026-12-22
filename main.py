"""
Extraction d'informations d'une image ou d'un PDF (ticket / facture).

Utilisation :
    python main.py data/exemples/ticket.pdf
    python main.py data/sroie_sample/img/000.jpg --deskew
    python main.py mon_dossier/            (traite toutes les images/PDF du dossier)

Résultat : affichage des champs + fichier JSON dans outputs/
"""
import argparse
import json
from pathlib import Path

from pipeline import executer_pipeline

EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def traiter(fichier, args, dossier_sortie):
    texte, champs = executer_pipeline(fichier, corriger_inclinaison=args.deskew, langue=args.lang)
    resultat = {"fichier": fichier.name, **champs}

    print(f"\n=== {fichier.name} ===")
    if args.texte:
        print("--- Texte brut OCR (phase 2) ---")
        print(texte.strip())
        print("--------------------------------")
    for cle, val in champs.items():
        print(f"  {cle:15s}: {val}")

    sortie = dossier_sortie / f"{fichier.stem}.json"
    sortie.write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")
    (dossier_sortie / f"{fichier.stem}_ocr.txt").write_text(texte, encoding="utf-8")
    return resultat


def main():
    p = argparse.ArgumentParser(description="OCR : extraction Date / Total / Numéro de facture")
    p.add_argument("chemin", help="image, PDF ou dossier")
    p.add_argument("--deskew", action="store_true", help="activer la correction d'inclinaison (phase 1)")
    p.add_argument("--lang", default="eng", help="langue Tesseract (eng, fra, ...)")
    p.add_argument("--texte", action="store_true", help="afficher le texte brut OCR")
    args = p.parse_args()

    chemin = Path(args.chemin)
    dossier_sortie = Path("outputs")
    dossier_sortie.mkdir(exist_ok=True)

    fichiers = sorted(f for f in chemin.iterdir() if f.suffix.lower() in EXTENSIONS) \
        if chemin.is_dir() else [chemin]

    resultats = [traiter(f, args, dossier_sortie) for f in fichiers]
    if len(resultats) > 1:
        (dossier_sortie / "resultats.json").write_text(
            json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats enregistrés dans {dossier_sortie.resolve()}")


if __name__ == "__main__":
    main()
