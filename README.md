# OCRfromPdfPng — Extraction de Date, Total et N° de facture par OCR

Pipeline de vision par ordinateur qui lit un ticket de caisse ou une facture (image ou PDF) et renvoie
la **date**, le **montant total** et le **numéro de facture** en JSON. Tout tourne sur CPU avec
Tesseract OCR, OpenCV et des expressions régulières dont la fiabilité est apprise sur 681 tickets réels.

Projet du module Vision par ordinateur (EMSI Rabat, filière IA & Data Science) — Sujet 4 :
*OCR-Based Information Extraction from Images and PDFs*.

![Extraction d'un PDF](docs/screenshots/extraction_pdf.png)

## Résultats

Mesurés sur le jeu SROIE (Kaggle), correspondance exacte avec la vérité terrain :

| Split | Tickets | Date | Total | N° facture détecté* |
|---|---|---|---|---|
| eval | 146 | 74,0 % | 74,0 % | 32,2 % |
| **test** | 146 | **79,5 %** | **74,7 %** | 36,3 % |

\* SROIE n'annote pas le numéro de facture : seul le taux de détection est mesuré.

La plupart des erreurs viennent de la lecture OCR (un chiffre lu « 6 » au lieu de « 5 », une date illisible),
pas des règles d'extraction.

## Les 4 phases

| Phase | Ce qui est fait | Fichier |
|---|---|---|
| 1. Prétraitement | PDF rendu en images à 150 DPI ; redressement optionnel (`--deskew`) par profil de projection, de -10° à +10° | `pipeline/phase1_pretraitement.py` |
| 2. Extraction | Texte brut avec Tesseract OCR (moteur LSTM `--oem 1`, mode bloc `--psm 6`) | `pipeline/phase2_extraction.py` |
| 3. Apprentissage | Règles regex nommées ; leur fiabilité est apprise sur le split train (lissage de Laplace) et stockée dans `models/modele_regex.json` | `pipeline/phase3_apprentissage.py`, `train.py` |
| 4. Reconnaissance | Choix du candidat de la règle la plus fiable, normalisation (JJ/MM/AAAA, 0.00), export JSON | `pipeline/phase4_reconnaissance.py` |

```
Image / PDF ─► [1] 150 DPI + deskew ─► [2] Tesseract ─► texte brut ─► [3] règles regex ─► [4] JSON
```

## Interface web

`streamlit run app.py` ouvre une interface sur http://localhost:8501 :

- **Extraction** : déposer un fichier et voir chaque phase (image prétraitée, texte OCR, candidats trouvés par les règles, champs finaux).
- **Modèle** : fiabilité apprise de chaque règle.
- **Évaluation** : précision sur eval et test, avec filtre sur les erreurs.

| Redressement d'un ticket incliné | Fiabilité apprise des règles |
|---|---|
| ![Deskew](docs/screenshots/deskew.png) | ![Modèle](docs/screenshots/modele.png) |

![Évaluation](docs/screenshots/evaluation.png)

## Installation

Prérequis : Python 3.10 ou plus et [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)
(sous Windows, dossier par défaut `C:\Program Files\Tesseract-OCR\`, détecté automatiquement).

```bash
git clone https://github.com/axhraf40/OCRfromPdfPng.git
cd OCRfromPdfPng
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Sous Windows, `installer.bat` installe Python, Tesseract et les bibliothèques ; `lancer_interface.bat`
crée `.venv` et lance l'interface ; `demo.bat` ouvre un menu de démonstration.

Linux : `sudo apt install tesseract-ocr`. macOS : `brew install tesseract`.

## Utilisation

```bash
streamlit run app.py                                     # interface web
python main.py data/exemples/facture_ticket_1.pdf        # un fichier
python main.py data/exemples/ticket_incline.jpg --deskew # avec redressement
python main.py data/exemples                             # tout un dossier
python evaluate.py                                       # échantillon de 40 tickets fourni
```

Sortie (`outputs/facture_ticket_1.json`) :

```json
{
  "fichier": "facture_ticket_1.pdf",
  "date": "05/03/2018",
  "total": "8.20",
  "numero_facture": "OR18030502160349"
}
```

### Entraîner et évaluer sur SROIE complet

Le jeu complet (973 tickets, 541 Mo) n'est pas dans le dépôt. Téléchargez-le sur
[Kaggle](https://www.kaggle.com/datasets/dattrinh12/sroie-dataset) et dézippez-le dans le dossier du projet :

```bash
python train.py    --dossier "archive (4)/train"   # phase 3 : 681 tickets
python evaluate.py --dossier "archive (4)/test"    # score final : 146 tickets
```

Le premier passage lit chaque ticket avec Tesseract (10 à 25 minutes) et met le texte en cache dans
`outputs/ocr_cache/` ; les suivants prennent quelques secondes.

## Structure

```
├── app.py                  interface Streamlit
├── main.py                 pipeline sur un fichier ou un dossier
├── train.py                phase 3 : entraînement
├── evaluate.py             précision sur un split
├── pipeline/               les 4 phases + lecture de SROIE et cache OCR
├── models/modele_regex.json
├── data/exemples/          2 factures PDF + 1 ticket incliné
├── data/sroie_sample/      40 tickets SROIE avec vérité terrain
└── docs/screenshots/
```

## Données

SROIE (ICDAR 2019), version Kaggle [dattrinh12/sroie-dataset](https://www.kaggle.com/datasets/dattrinh12/sroie-dataset),
licence CC0. L'échantillon de 40 tickets vient du dépôt public
[zzzDavid/ICDAR-2019-SROIE](https://github.com/zzzDavid/ICDAR-2019-SROIE) (licence MIT).
