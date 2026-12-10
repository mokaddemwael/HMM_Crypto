"""Construction de la table de travail à partir des données brutes.

Le notebook lit ``data/processed/<TICKER>_1d_clean.csv``, mais aucune cellule du
dépôt ne produit ce fichier. On le reconstruit ici avec la règle annoncée par
l'équipe : on ne garde que les observations admissibles (voir
:mod:`hmm_crypto.data.validation`) dans la période d'étude. Aucune valeur n'est
imputée ni modifiée : les mouvements extrêmes sont conservés.
"""

from __future__ import annotations

import pandas as pd

from hmm_crypto.data.loader import REQUIRED_COLUMNS
from hmm_crypto.data.validation import ValidationReport


def clean_ohlcv(frame: pd.DataFrame, report: ValidationReport) -> pd.DataFrame:
    """Renvoie une copie triée, réduite aux lignes admissibles et aux colonnes OHLCV."""
    if len(report.admissible) != len(frame):
        raise ValueError("Le rapport de validation ne correspond pas à cette série")
    kept = frame.loc[report.admissible.to_numpy(), list(REQUIRED_COLUMNS)].copy()
    kept = kept.sort_index()
    if not kept.index.is_unique:  # garanti par la validation, vérifié par sécurité
        raise ValueError("Dates dupliquées après nettoyage")
    return kept
