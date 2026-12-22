"""
PHASE 1 — Prétraitement (Optionnelle/Standard)

Exigence du cahier des charges :
  « Conversion des pages PDF en images de résolution moyenne (150 DPI)
    et correction optionnelle de l'inclinaison. »
"""
from pathlib import Path

import cv2
import pymupdf as fitz  # PyMuPDF : convertit les PDF en images sans installer Poppler
import numpy as np

DPI = 150  # résolution moyenne imposée par le cahier des charges


def pdf_vers_images(chemin_pdf, dpi=DPI):
    """Convertit chaque page d'un PDF en image (tableau numpy BGR) à 150 DPI."""
    images = []
    with fitz.open(chemin_pdf) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            images.append(img)
    return images


def charger_image(chemin_image):
    """Lit une image (JPG, PNG...) depuis le disque."""
    # np.fromfile + imdecode : fonctionne aussi avec les chemins Windows contenant des espaces/accents
    data = np.fromfile(str(chemin_image), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {chemin_image}")
    return img


def estimer_angle(img_gris, angle_max=10, pas=0.5):
    """
    Estime l'angle d'inclinaison du texte (en degrés) par profil de projection :
    on teste plusieurs angles ; quand le texte est bien horizontal, les lignes de
    texte et les interlignes sont nettement séparées -> la variance de la somme
    des pixels par ligne est maximale.
    """
    # Image réduite (plus rapide) et binarisée : texte en blanc sur fond noir
    echelle = 800 / max(img_gris.shape)
    petite = cv2.resize(img_gris, None, fx=echelle, fy=echelle) if echelle < 1 else img_gris
    binaire = cv2.threshold(petite, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = binaire.shape

    meilleur_angle, meilleur_score = 0.0, -1.0
    for angle in np.arange(-angle_max, angle_max + pas, pas):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        tournee = cv2.warpAffine(binaire, M, (w, h), flags=cv2.INTER_NEAREST)
        score = np.var(tournee.sum(axis=1, dtype=np.float64))
        if score > meilleur_score:
            meilleur_angle, meilleur_score = float(angle), score
    return meilleur_angle


def corriger_inclinaison(img):
    """Redresse l'image si elle est inclinée (correction optionnelle)."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    angle = estimer_angle(gris)
    if abs(angle) < 0.5:  # déjà droite
        return img, 0.0
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    redressee = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    return redressee, angle


def pretraiter(chemin, corriger=False):
    """
    Point d'entrée de la phase 1.
    - PDF  -> une image par page à 150 DPI
    - Image -> chargée telle quelle
    - corriger=True -> correction de l'inclinaison
    Renvoie une liste d'images prêtes pour l'OCR.
    """
    chemin = Path(chemin)
    if chemin.suffix.lower() == ".pdf":
        images = pdf_vers_images(chemin)
    else:
        images = [charger_image(chemin)]

    if corriger:
        images = [corriger_inclinaison(img)[0] for img in images]
    return images
