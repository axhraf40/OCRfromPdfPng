"""
Interface web du projet OCR (Sujet 4).

    streamlit run app.py

Onglets :
  1. Extraction  : déposer une image ou un PDF -> les 4 phases du pipeline, étape par étape
  2. Modèle      : fiabilité apprise de chaque règle regex (phase 3)
  3. Évaluation  : précision mesurée sur les splits eval et test de SROIE
  4. Le projet   : rappel du cahier des charges
"""
import json
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from pipeline.phase1_pretraitement import corriger_inclinaison, pretraiter
from pipeline.phase2_extraction import extraire_texte
from pipeline.phase3_apprentissage import CHEMIN_MODELE, candidats_date, candidats_total, charger_modele
from pipeline.phase4_reconnaissance import _fiabilite, reconnaitre

RACINE = Path(__file__).parent
EXEMPLES = sorted((RACINE / "data" / "exemples").glob("*")) + sorted((RACINE / "data" / "sroie_sample" / "img").glob("*.jpg"))[:3]

st.set_page_config(page_title="OCR — Date, Total, N° facture", page_icon="🧾", layout="wide")
st.markdown("""
<style>
  .champ {border:1px solid #d0d7de; border-radius:10px; padding:14px 18px; background:#f6f8fa;}
  .champ .label {font-size:0.85rem; color:#57606a; text-transform:uppercase; letter-spacing:.04em;}
  .champ .val {font-size:1.6rem; font-weight:700; color:#1f3a5f; font-family:ui-monospace, Consolas, monospace;}
  .champ .vide {font-size:1.2rem; color:#a0a0a0;}
  .phase {font-weight:700; color:#1f3a5f; font-size:1.05rem; margin:.4rem 0 .2rem 0;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def executer(contenu: bytes, suffixe: str, deskew: bool, langue: str):
    """Phases 1 et 2 sur le fichier déposé (mis en cache par Streamlit)."""
    with tempfile.NamedTemporaryFile(suffix=suffixe, delete=False) as f:
        f.write(contenu)
        chemin = f.name
    originales = pretraiter(chemin, corriger=False)
    pages, angles = [], []
    for img in originales:
        if deskew:
            img2, angle = corriger_inclinaison(img)
        else:
            img2, angle = img, 0.0
        pages.append(img2)
        angles.append(angle)
    textes = [extraire_texte(p, langue) for p in pages]
    return originales, pages, angles, textes


def carte(label, valeur):
    contenu = f'<div class="val">{valeur}</div>' if valeur else '<div class="vide">non trouvé</div>'
    st.markdown(f'<div class="champ"><div class="label">{label}</div>{contenu}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.title("🧾 OCR factures")
    st.caption("Sujet 4 — Extraction d'informations à partir d'images et de PDF")
    deskew = st.toggle("Correction de l'inclinaison (--deskew)", value=False,
                       help="Phase 1 : redresse le document avant l'OCR (de -10° à +10°).")
    langue = st.selectbox("Langue Tesseract", ["eng", "fra"], index=0,
                          help="« fra » demande le modèle français de Tesseract.")
    modele = charger_modele()
    if modele:
        st.success(f"Modèle regex chargé : appris sur {modele['nb_tickets_entrainement']} tickets")
    else:
        st.warning("Aucun modèle entraîné : règles par défaut. Lancez `python train.py`.")

onglet1, onglet2, onglet3, onglet4 = st.tabs(["🔎 Extraction", "🧠 Modèle (phase 3)", "📊 Évaluation", "📄 Le projet"])

# ---------------------------------------------------------------- 1. extraction
with onglet1:
    gauche, droite = st.columns([1, 1])
    with gauche:
        fichier = st.file_uploader("Déposez un ticket ou une facture", type=["pdf", "jpg", "jpeg", "png", "tif", "tiff", "bmp"])
    with droite:
        noms = ["—"] + [p.name for p in EXEMPLES]
        choix = st.selectbox("… ou choisissez un exemple", noms)

    contenu, nom = None, None
    if fichier is not None:
        contenu, nom = fichier.getvalue(), fichier.name
    elif choix != "—":
        chemin = next(p for p in EXEMPLES if p.name == choix)
        contenu, nom = chemin.read_bytes(), chemin.name

    if contenu is None:
        st.info("Déposez un fichier ou choisissez un exemple pour lancer le pipeline.")
    else:
        with st.spinner("Phases 1 et 2 : prétraitement et OCR Tesseract…"):
            originales, pages, angles, textes = executer(contenu, Path(nom).suffix.lower(), deskew, langue)
        texte = "\n".join(textes)
        champs = reconnaitre(texte, modele)

        st.markdown('<div class="phase">Phase 4 — Champs extraits</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            carte("Date", champs["date"])
        with c2:
            carte("Total", champs["total"])
        with c3:
            carte("Numéro de facture", champs["numero_facture"])

        resultat = {"fichier": nom, **champs}
        st.download_button("Télécharger le JSON", json.dumps(resultat, indent=2, ensure_ascii=False),
                           file_name=f"{Path(nom).stem}.json", mime="application/json")

        st.divider()
        num = 0
        if len(pages) > 1:
            num = st.slider("Page", 1, len(pages), 1) - 1
        col_img, col_txt = st.columns([1, 1])
        with col_img:
            h, w = pages[num].shape[:2]
            titre = f"Phase 1 — Image prétraitée ({w} × {h} px"
            titre += ", PDF rendu à 150 DPI)" if nom.lower().endswith(".pdf") else ")"
            st.markdown(f'<div class="phase">{titre}</div>', unsafe_allow_html=True)
            if deskew:
                st.caption(f"Angle corrigé : {angles[num]:+.1f}°")
                a, b = st.columns(2)
                a.image(cv2.cvtColor(originales[num], cv2.COLOR_BGR2RGB), caption="Avant", use_container_width=True)
                b.image(cv2.cvtColor(pages[num], cv2.COLOR_BGR2RGB), caption="Après", use_container_width=True)
            else:
                st.image(cv2.cvtColor(pages[num], cv2.COLOR_BGR2RGB), use_container_width=True)
        with col_txt:
            st.markdown('<div class="phase">Phase 2 — Texte brut (Tesseract OCR)</div>', unsafe_allow_html=True)
            st.code(textes[num] or "(aucun texte reconnu)", language=None)

        st.markdown('<div class="phase">Phase 3 — Candidats trouvés par les règles regex</div>', unsafe_allow_html=True)
        cd, ct = st.columns(2)
        dates = [{"ligne": i + 1, "date": d, "règle": r, "fiabilité": _fiabilite("date", r, modele)}
                 for r, i, d in candidats_date(texte)]
        totaux = [{"ligne": i + 1, "montant": f"{m:.2f}", "règle": max(rs, key=lambda x: _fiabilite("total", x, modele)),
                   "fiabilité": max(_fiabilite("total", x, modele) for x in rs)} for rs, i, m in candidats_total(texte)]
        with cd:
            st.caption("Dates candidates (la plus fiable est retenue)")
            if dates:
                st.dataframe(pd.DataFrame(dates).style.format({"fiabilité": "{:.1%}"}), hide_index=True, use_container_width=True)
            else:
                st.write("Aucune date trouvée.")
        with ct:
            st.caption("Lignes « Total » candidates (la plus fiable est retenue)")
            if totaux:
                st.dataframe(pd.DataFrame(totaux).style.format({"fiabilité": "{:.1%}"}), hide_index=True, use_container_width=True)
            else:
                st.write("Aucune ligne « Total » : repli sur le sous-total ou le plus grand montant.")

# ---------------------------------------------------------------- 2. modèle
with onglet2:
    if not modele:
        st.warning("Aucun modèle : lancez `python train.py --dossier \"archive (4)/train\"`.")
    else:
        st.markdown(f"Fiabilité de chaque règle, apprise sur **{modele['nb_tickets_entrainement']} tickets** du split train "
                    f"(`{CHEMIN_MODELE}`). Fiabilité = (bonnes réponses + 1) / (candidats proposés + 2).")
        for champ, titre in (("total", "Règles du TOTAL"), ("date", "Règles de la DATE")):
            df = pd.DataFrame([{"règle": r, "proposés": s["proposes"], "corrects": s["corrects"], "fiabilité": s["fiabilite"]}
                               for r, s in modele[champ].items()])
            st.subheader(titre)
            a, b = st.columns([1, 1])
            a.dataframe(df.style.format({"fiabilité": "{:.1%}"}), hide_index=True, use_container_width=True)
            b.bar_chart(df.set_index("règle")["fiabilité"] * 100, horizontal=True, y_label="", x_label="fiabilité (%)")

# ---------------------------------------------------------------- 3. évaluation
with onglet3:
    splits = {s: RACINE / "outputs" / f"evaluation_{s}.csv" for s in ("test", "eval")}
    dispo = [s for s, p in splits.items() if p.exists()]
    if not dispo:
        st.warning("Aucune évaluation : lancez `python evaluate.py --dossier \"archive (4)/test\"`.")
    else:
        split = st.radio("Split SROIE", dispo, horizontal=True)
        df = pd.read_csv(splits[split])
        for c in ("date_ok", "total_ok"):
            df[c] = df[c].astype(str) == "True"
        n = len(df)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tickets évalués", n)
        m2.metric("Précision Date", f"{df.date_ok.mean():.1%}", f"{df.date_ok.sum()}/{n}", delta_color="off")
        m3.metric("Précision Total", f"{df.total_ok.mean():.1%}", f"{df.total_ok.sum()}/{n}", delta_color="off")
        m4.metric("N° facture détecté", f"{df.numero_facture.notna().mean():.1%}", "non annoté dans SROIE", delta_color="off")
        filtre = st.selectbox("Afficher", ["Tous les tickets", "Erreurs sur la date", "Erreurs sur le total"])
        vue = df
        if filtre == "Erreurs sur la date":
            vue = df[~df.date_ok]
        elif filtre == "Erreurs sur le total":
            vue = df[~df.total_ok]
        st.dataframe(vue, hide_index=True, use_container_width=True, height=420)
        st.caption("Commande : `python evaluate.py --dossier \"archive (4)/test\"` — détail dans outputs/evaluation_<split>.csv")

# ---------------------------------------------------------------- 4. projet
with onglet4:
    st.subheader("Cahier des charges — Sujet 4")
    st.markdown("""
| Phase | Exigence | Fichier |
|---|---|---|
| 1. Prétraitement | PDF → images 150 DPI, correction optionnelle de l'inclinaison | `pipeline/phase1_pretraitement.py` |
| 2. Extraction de caractéristiques | Texte brut avec Tesseract OCR sur CPU | `pipeline/phase2_extraction.py` |
| 3. Apprentissage | Modélisation par expressions régulières | `pipeline/phase3_apprentissage.py`, `train.py` |
| 4. Reconnaissance | Extraction et structuration : Date, Total, N° facture | `pipeline/phase4_reconnaissance.py` |

**Données :** SROIE (Kaggle), 973 tickets — train 681 / eval 146 / test 146.
""")
