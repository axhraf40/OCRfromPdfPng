"""Pipeline OCR en 4 phases (Sujet 4 du cahier des charges)."""
from pipeline.phase1_pretraitement import pretraiter
from pipeline.phase2_extraction import extraire_texte_pages
from pipeline.phase4_reconnaissance import reconnaitre


def executer_pipeline(chemin, corriger_inclinaison=False, langue="eng"):
    """Phase 1 -> Phase 2 -> (modèles Phase 3) -> Phase 4."""
    images = pretraiter(chemin, corriger=corriger_inclinaison)   # Phase 1
    texte = extraire_texte_pages(images, langue=langue)           # Phase 2
    champs = reconnaitre(texte)                                   # Phases 3 + 4
    return texte, champs
