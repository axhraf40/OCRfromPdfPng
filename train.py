"""
PHASE 3 — Entraînement du modèle regex sur le split TRAIN de SROIE.

    python train.py --dossier "archive (4)/train"

1. Phases 1 + 2 sur chaque ticket de train (le texte OCR est mis en cache)
2. Phase 3 : apprentissage de la fiabilité de chaque règle regex
3. Sauvegarde du modèle dans models/modele_regex.json
"""
import argparse
import time

from pipeline.dataset import (
    dossier_cache_pour, lister_tickets, normaliser_date, normaliser_total, texte_ocr,
)
from pipeline.phase3_apprentissage import CHEMIN_MODELE, entrainer, sauvegarder_modele


def main():
    p = argparse.ArgumentParser(description="Entraîner le modèle regex (phase 3)")
    p.add_argument("--dossier", default="archive (4)/train", help="split d'entraînement (img/ + entities/)")
    p.add_argument("--deskew", action="store_true", help="correction d'inclinaison (phase 1)")
    args = p.parse_args()

    tickets = lister_tickets(args.dossier)
    cache = dossier_cache_pour(args.dossier)
    print(f"{len(tickets)} tickets d'entraînement dans {args.dossier}")
    print("Phases 1 + 2 (OCR Tesseract) — le texte est mis en cache dans", cache)

    exemples, debut = [], time.time()
    for k, (img, verite) in enumerate(tickets, 1):
        texte = texte_ocr(img, cache, args.deskew)
        exemples.append((texte, normaliser_date(verite.get("date")), normaliser_total(verite.get("total"))))
        if k % 50 == 0 or k == len(tickets):
            print(f"  OCR {k}/{len(tickets)}  ({time.time() - debut:.0f} s)")

    print("\nPhase 3 : apprentissage de la fiabilité des règles regex...")
    modele = entrainer(exemples)
    sauvegarder_modele(modele)

    for champ in ("date", "total"):
        print(f"\nRègles {champ.upper()} (fiabilité apprise sur train) :")
        print(f"  {'règle':24s} {'proposés':>9s} {'corrects':>9s} {'fiabilité':>10s}")
        for regle, s in modele[champ].items():
            print(f"  {regle:24s} {s['proposes']:9d} {s['corrects']:9d} {s['fiabilite']:10.1%}")
    print(f"\nModèle enregistré dans {CHEMIN_MODELE}")


if __name__ == "__main__":
    main()
