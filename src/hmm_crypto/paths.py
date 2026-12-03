"""Localisation de la racine du projet et résolution sûre des chemins.

Le notebook de l'équipe contient des chemins absolus (``C:\\HMM_Crypto``) qui ne
fonctionnent que sur une machine. Ici, la racine est retrouvée à partir d'un
marqueur (``pyproject.toml``), et tout chemin relatif issu de la configuration
est contraint de rester à l'intérieur du projet.
"""

from __future__ import annotations

import os
from pathlib import Path

_MARKER = "pyproject.toml"
_ENV_VAR = "HMM_CRYPTO_ROOT"


class PathOutsideProjectError(ValueError):
    """Levée lorsqu'un chemin résolu sort de la racine du projet."""


def project_root(start: Path | None = None) -> Path:
    """Renvoie la racine du projet.

    Ordre de recherche : variable d'environnement ``HMM_CRYPTO_ROOT``, puis
    remontée depuis ``start`` (ou le répertoire courant) jusqu'au premier dossier
    contenant ``pyproject.toml``.
    """
    env_root = os.environ.get(_ENV_VAR)
    if env_root:
        root = Path(env_root).expanduser().resolve()
        if not (root / _MARKER).is_file():
            raise FileNotFoundError(f"{_ENV_VAR}={root} ne contient pas {_MARKER}")
        return root

    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / _MARKER).is_file():
            return candidate
    raise FileNotFoundError(
        f"Racine du projet introuvable depuis {current} : aucun {_MARKER}. "
        f"Lancer depuis le dépôt ou définir {_ENV_VAR}."
    )


def resolve_in_project(relative: str | Path, root: Path | None = None) -> Path:
    """Résout ``relative`` sous la racine et refuse toute sortie du projet.

    Protège contre les chemins absolus ou les ``..`` glissés dans la
    configuration (traversée de répertoires).
    """
    base = (root or project_root()).resolve()
    candidate = Path(relative)
    if candidate.is_absolute():
        raise PathOutsideProjectError(f"Chemin absolu refusé : {candidate}")
    resolved = (base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise PathOutsideProjectError(f"{relative!s} sort du projet ({base})")
    return resolved
