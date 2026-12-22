"""
PHASE 4 — Reconnaissance / Inférence (Recognition)

Exigence du cahier des charges :
  « Recherche, extraction automatique et structuration des champs cibles
    (ex : Date, Total, Numéro de facture). »

On applique les règles regex de la phase 3 au texte brut de la phase 2. Quand
plusieurs candidats sont trouvés, on garde celui dont la règle a la meilleure
fiabilité apprise sur le split train (models/modele_regex.json). Le résultat
est structuré dans un dictionnaire (exporté en JSON).
"""
from pipeline.phase3_apprentissage import (
    LIGNES_PAIEMENT, MOTIF_FACTURE, MOT_CLE_SOUS_TOTAL, candidats_date, candidats_total,
    charger_modele, montants,
)

# Fiabilités utilisées tant qu'aucun modèle n'a été entraîné (python train.py)
PAR_DEFAUT = {
    "date": {"+ mot-clé": 0.9, "": 0.6},
    "total": {"total arrondi": 0.9, "net total": 0.8, "grand total": 0.8, "total / amount due": 0.8,
              "total amount": 0.7, "total payable": 0.7, "total incl. taxe": 0.7,
              "total sales": 0.6, "total (seul)": 0.5},
}

_modele_charge = charger_modele()


def _fiabilite(champ, regle, modele):
    if modele and regle in modele.get(champ, {}):
        return modele[champ][regle]["fiabilite"]
    if champ == "date":
        return PAR_DEFAUT["date"]["+ mot-clé" if regle.endswith("mot-clé") else ""]
    return PAR_DEFAUT["total"].get(regle, 0.3)


def rechercher_date(texte, modele=None):
    """Date au format JJ/MM/AAAA (ou None) : la plus fiable, puis la première du ticket."""
    modele = modele or _modele_charge
    cands = candidats_date(texte)
    if not cands:
        return None
    return max(cands, key=lambda c: (_fiabilite("date", c[0], modele), -c[1]))[2]


def rechercher_total(texte, modele=None):
    """Montant total "0.00" (ou None) : la règle la plus fiable, puis la ligne la plus basse."""
    modele = modele or _modele_charge
    cands = candidats_total(texte)
    if cands:
        meilleur = max(cands, key=lambda c: (max(_fiabilite("total", r, modele) for r in c[0]), c[1]))
        return f"{meilleur[2]:.2f}"

    lignes = texte.splitlines()
    # Repli 1 : pas de ligne "Total" -> le sous-total
    for ligne in lignes:
        if MOT_CLE_SOUS_TOTAL.search(ligne) and montants(ligne):
            return f"{montants(ligne)[-1]:.2f}"
    # Repli 2 : le plus grand montant (hors lignes de paiement : espèces, monnaie rendue...)
    tous = [x for l in lignes if not LIGNES_PAIEMENT.search(l) for x in montants(l)]
    return f"{max(tous):.2f}" if tous else None


def rechercher_numero_facture(texte):
    """Numéro de facture / ticket (ou None)."""
    for ligne in texte.splitlines():
        m = MOTIF_FACTURE.search(ligne)
        if m:
            num = m.group("num").strip(".-/").replace(". ", "").replace(" ", "")
            # un numéro contient au moins un chiffre et au moins 4 caractères
            if len(num) >= 4 and any(c.isdigit() for c in num):
                return num
    return None


def reconnaitre(texte, modele=None):
    """Structure les champs cibles extraits du texte OCR."""
    return {
        "date": rechercher_date(texte, modele),
        "total": rechercher_total(texte, modele),
        "numero_facture": rechercher_numero_facture(texte),
    }
