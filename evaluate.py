"""
Évaluation du pipeline complet (phases 1 -> 4) sur un split SROIE.

    python evaluate.py --dossier "archive (4)/eval"     # validation
    python evaluate.py --dossier "archive (4)/test"     # score final
    python evaluate.py                                   # échantillon data/sroie_sample

SROIE annote "date" et "total" : on mesure la précision (correspondance exacte).
SROIE n'annote pas le numéro de facture : on mesure seulement son taux de détection.
"""
import argparse
import csv
from pathlib import Path

from pipeline.dataset import (
    dossier_cache_pour, lister_tickets, normaliser_date, normaliser_total, texte_ocr,
)
from pipeline.phase3_apprentissage import CHEMIN_MODELE, charger_modele
from pipeline.phase4_reconnaissance import reconnaitre


def main():
    p = argparse.ArgumentParser(description="Évaluer le pipeline OCR sur SROIE")
    p.add_argument("--dossier", default="data/sroie_sample", help="split à évaluer (img/ + entities/)")
    p.add_argument("--deskew", action="store_true", help="correction d'inclinaison (phase 1)")
    p.add_argument("--detail", action="store_true", help="afficher le résultat de chaque ticket")
    args = p.parse_args()

    modele = charger_modele()
    print("Modèle :", f"{CHEMIN_MODELE} (entraîné sur {modele['nb_tickets_entrainement']} tickets)"
          if modele else "aucun modèle entraîné -> règles par défaut (lancez train.py)")

    tickets = lister_tickets(args.dossier)
    cache = dossier_cache_pour(args.dossier)
    ok_date = ok_total = facture = 0
    lignes = []

    for k, (img, verite) in enumerate(tickets, 1):
        texte = texte_ocr(img, cache, args.deskew)              # phases 1 + 2
        pred = reconnaitre(texte, modele)                        # phases 3 + 4
        date_v, total_v = normaliser_date(verite.get("date")), normaliser_total(verite.get("total"))
        d_ok, t_ok = pred["date"] == date_v, pred["total"] == total_v
        ok_date += d_ok
        ok_total += t_ok
        facture += pred["numero_facture"] is not None
        lignes.append([img.name, verite.get("date"), pred["date"], d_ok,
                       verite.get("total"), pred["total"], t_ok, pred["numero_facture"]])
        if args.detail:
            print(f"{img.name}  date {'OK ' if d_ok else 'NON'} ({pred['date']} / {date_v})"
                  f"   total {'OK ' if t_ok else 'NON'} ({pred['total']} / {total_v})")
        elif k % 50 == 0:
            print(f"  {k}/{len(tickets)} tickets traités")

    n = len(tickets)
    print(f"\n===== RÉSULTATS : {args.dossier} =====")
    print(f"Tickets évalués      : {n}")
    print(f"Précision Date       : {ok_date / n:.1%}  ({ok_date}/{n})")
    print(f"Précision Total      : {ok_total / n:.1%}  ({ok_total}/{n})")
    print(f"N° facture détecté   : {facture / n:.1%}  ({facture}/{n})  (non annoté dans SROIE)")

    sortie = Path("outputs") / f"evaluation_{Path(args.dossier).name}.csv"
    sortie.parent.mkdir(exist_ok=True)
    with open(sortie, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fichier", "date_vraie", "date_predite", "date_ok",
                    "total_vrai", "total_predit", "total_ok", "numero_facture"])
        w.writerows(lignes)
    print(f"Détail par ticket : {sortie}")


if __name__ == "__main__":
    main()
