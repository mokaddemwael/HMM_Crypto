"""Reproductibilité : une seule graine pilote tous les générateurs aléatoires."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> np.random.Generator:
    """Fixe les graines de ``random`` et de numpy.

    ``PYTHONHASHSEED`` est aussi exporté, mais il n'agit que sur les processus
    enfants (le hachage du processus courant est déjà initialisé).

    Renvoie un ``numpy.random.Generator`` dédié, à transmettre explicitement aux
    fonctions qui tirent des nombres aléatoires (préférable à l'état global).
    """
    if seed < 0:
        raise ValueError("La graine doit être positive ou nulle")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - pour les bibliothèques tierces qui l'utilisent encore
    return np.random.default_rng(seed)
