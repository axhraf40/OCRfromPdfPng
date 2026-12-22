"""
PHASE 3 — Apprentissage / Entraînement (Learning)

Exigence du cahier des charges :
  « Modélisation par expressions régulières (Regex) en Python
    ou d'un classifieur de motifs textuels. »

Le « modèle » est un ensemble de règles regex nommées, une famille par champ :
  - DATE            : formats de date (avec ou sans le mot-clé "Date" sur la ligne)
  - TOTAL           : mots-clés du montant final ("Grand Total", "Total Rounded"...)
  - NUMÉRO FACTURE  : mot-clé "Invoice / Receipt / Bill / Doc No" + identifiant

ENTRAÎNEMENT (fonction `entrainer`) : sur les tickets du split `train` de SROIE,
on applique chaque règle au texte OCR et on compte combien de fois le candidat
qu'elle propose est la bonne réponse (vérité terrain). Chaque règle reçoit ainsi
un score de fiabilité appris :

        fiabilité = (bonnes réponses + 1) / (candidats proposés + 2)

(lissage de Laplace pour les règles rarement vues). Ces scores sont enregistrés
dans models/modele_regex.json, puis la phase 4 les utilise pour choisir le
meilleur candidat quand plusieurs règles proposent une réponse.

Le numéro de facture n'est pas annoté dans SROIE : sa règle n'est donc pas
entraînée (règle fixe).
"""
import json
import re
from pathlib import Path

CHEMIN_MODELE = Path("models/modele_regex.json")

# ---------------------------------------------------------------------------
# Règles DATE
# ---------------------------------------------------------------------------
MOIS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
_MOIS_RE = "|".join(MOIS)

FORMATS_DATE = {
    # 25/12/2018, 29-12-2017, 25.12.2018, 25/12/18
    "jj/mm/aaaa": re.compile(r"\b(?P<j>[0-3]?\d)\s?[/\-.]\s?(?P<m>[01]?\d)\s?[/\-.]\s?(?P<a>(?:19|20)\d{2}|\d{2})\b"),
    # 2018-12-25, 2018/12/25
    "aaaa/mm/jj": re.compile(r"\b(?P<a>(?:19|20)\d{2})[/\-.](?P<m>[01]?\d)[/\-.](?P<j>[0-3]?\d)\b"),
    # 05 Mar 2018, 05-MAR-18 — (?<!\d) tolère une lettre parasite collée par l'OCR ("O05 Mar 2018")
    "jj mois aaaa": re.compile(rf"(?<!\d)(?P<j>[0-3]?\d)[\s\-/]*(?P<mt>{_MOIS_RE})[A-Z]*[\s\-/,]*(?P<a>(?:19|20)\d{{2}}|\d{{2}})\b", re.I),
}
MOT_CLE_DATE = re.compile(r"\bdat[ea]\b", re.I)


def nom_regle_date(format_date, ligne):
    """Nom de la règle date = format + présence du mot-clé « Date » sur la ligne."""
    return f"{format_date} + mot-clé" if MOT_CLE_DATE.search(ligne) else format_date


# ---------------------------------------------------------------------------
# Règles TOTAL
# ---------------------------------------------------------------------------
# Montant : 9.00 / 1,234.50 / 60,30 / $8.20 / RM 14.10
MOTIF_MONTANT = re.compile(r"(?<![\d.,])(\d{1,3}(?:[,\s]\d{3})*|\d+)\s?[.,]\s?(\d{2})(?![\d])")

# "TOTAL" tolérant aux erreurs OCR : "Tota!", "TOTAl", "{OTAL", "OTAL"
T = r"(?:t|\{|\(|\b)ota[l1i!]"

REGLES_TOTAL = {
    "total arrondi":    re.compile(rf"round\w*\s*:?\w*\s*{T}|{T}\w*\s*(amt)?\s*round|{T}\s*after\s*adj", re.I),
    "net total":        re.compile(rf"\bnett?\s*{T}", re.I),
    "grand total":      re.compile(rf"grand\s*{T}", re.I),
    "total / amount due": re.compile(rf"{T}\s*due|amount\s*due", re.I),
    "total amount":     re.compile(rf"{T}\s*(amount|amt)\b", re.I),
    "total payable":    re.compile(rf"{T}\s*payable", re.I),
    "total incl. taxe": re.compile(rf"{T}\s*\(?\s*inc", re.I),
    "total sales":      re.compile(rf"{T}\s*sales?", re.I),
    "total (seul)":     re.compile(rf"{T}\b|\bttl\b", re.I),
}
# Lignes "total" à ignorer : sous-total, hors taxe, nombre d'articles, taxe seule...
EXCLUSIONS_TOTAL = re.compile(
    r"sub\s*-?\s*to|excl|ex\.?\s*gst|before|total\s*items?|items?\s*\(?s?\)?\s*:|qty|quantity|"
    r"discount|disc\b|saving|tax\s*total|total\s*(gst|tax)|gst\s*total|rounding|adjust",
    re.I,
)
# Le récapitulatif de TVA/GST en bas des tickets contient aussi des "Total" qui ne sont
# pas le total à payer : on arrête la recherche à cet endroit ("Sumaary", "Susmary"...).
DEBUT_RECAP_TAXE = re.compile(r"\bs[uw]\w{0,3}a[rn]?y\b|summ|analysis|(gst|tax)\s*code", re.I)
# Replis quand aucune ligne "Total" n'est trouvée
MOT_CLE_SOUS_TOTAL = re.compile(r"sub\s*-?\s*to\w*", re.I)
LIGNES_PAIEMENT = re.compile(r"cash|change|tender|paid|payment|credit|card|visa|master|received|balance", re.I)

# ---------------------------------------------------------------------------
# Règle NUMÉRO DE FACTURE (fixe : non annoté dans SROIE)
# ---------------------------------------------------------------------------
MOTIF_FACTURE = re.compile(
    r"(?:in\w{3,5}|receipt|rcpt|bill|doc\w*|cash\s*bill|slip|trans\w*|ref)"  # mot-clé (tolérant OCR)
    r"\s*(?:(?:no|n[o0]|mo|ho|number|num)\b\.?)?[\s.:;#]*"                    # "No" / "#" / ":"
    r"(?P<num>[A-Z0-9][A-Z0-9\-/.]{1,24}(?:\s\d{3,})?)",                      # identifiant
    re.I,
)

# ---------------------------------------------------------------------------
# Fonctions communes à l'entraînement (phase 3) et à l'inférence (phase 4)
# ---------------------------------------------------------------------------
def montants(ligne):
    """Tous les montants d'une ligne, en float."""
    return [float(f"{e.replace(',', '').replace(' ', '')}.{d}") for e, d in MOTIF_MONTANT.findall(ligne)]


def candidats_date(texte):
    """Liste de (règle, n° de ligne, date JJ/MM/AAAA) trouvés dans le texte."""
    resultats = []
    for i, ligne in enumerate(texte.splitlines()):
        for fmt, motif in FORMATS_DATE.items():
            for m in motif.finditer(ligne):
                g = m.groupdict()
                j = int(g["j"])
                mois = MOIS[g["mt"][:3].upper()] if g.get("mt") else int(g["m"])
                a = int(g["a"]) + (2000 if int(g["a"]) < 100 else 0)
                if 1 <= j <= 31 and 1 <= mois <= 12 and 1990 <= a <= 2099:
                    resultats.append((nom_regle_date(fmt, ligne), i, f"{j:02d}/{mois:02d}/{a}"))
    return resultats


def candidats_total(texte):
    """Liste de (règles qui ont reconnu la ligne, n° de ligne, montant)."""
    lignes = texte.splitlines()
    resultats = []
    for i, ligne in enumerate(lignes):
        if DEBUT_RECAP_TAXE.search(ligne):
            break
        if EXCLUSIONS_TOTAL.search(ligne):
            continue
        regles = [nom for nom, motif in REGLES_TOTAL.items() if motif.search(ligne)]
        if not regles:
            continue
        vals = montants(ligne)
        if not vals and i + 1 < len(lignes):  # montant parfois sur la ligne suivante
            vals = montants(lignes[i + 1])
        if vals:
            resultats.append((regles, i, vals[-1]))
    return resultats


# ---------------------------------------------------------------------------
# ENTRAÎNEMENT
# ---------------------------------------------------------------------------
def entrainer(exemples):
    """
    exemples : liste de (texte_ocr, date_vraie 'JJ/MM/AAAA', total_vrai '0.00').
    Renvoie le modèle : fiabilité apprise de chaque règle.
    """
    stats = {"date": {}, "total": {}}

    def compter(champ, regle, correct):
        s = stats[champ].setdefault(regle, {"proposes": 0, "corrects": 0})
        s["proposes"] += 1
        s["corrects"] += int(correct)

    for texte, date_vraie, total_vrai in exemples:
        for regle, _, date in candidats_date(texte):
            compter("date", regle, date == date_vraie)
        for regles, _, montant in candidats_total(texte):
            for regle in regles:
                compter("total", regle, f"{montant:.2f}" == total_vrai)

    modele = {"nb_tickets_entrainement": len(exemples)}
    for champ, regles in stats.items():
        modele[champ] = {
            regle: {**s, "fiabilite": round((s["corrects"] + 1) / (s["proposes"] + 2), 4)}
            for regle, s in sorted(regles.items(), key=lambda kv: -(kv[1]["corrects"] + 1) / (kv[1]["proposes"] + 2))
        }
    return modele


def sauvegarder_modele(modele, chemin=CHEMIN_MODELE):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(modele, indent=2, ensure_ascii=False), encoding="utf-8")


def charger_modele(chemin=CHEMIN_MODELE):
    """Charge le modèle entraîné ; None s'il n'existe pas encore (règles par défaut)."""
    chemin = Path(chemin)
    if chemin.exists():
        return json.loads(chemin.read_text(encoding="utf-8"))
    return None
