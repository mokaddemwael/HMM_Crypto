"""Couche données : lecture en lecture seule, validation OHLCV et intégrité.

Les symboles de :mod:`integrity` sont importés à la demande : ce module est aussi
un script (``python -m hmm_crypto.data.integrity``), et l'importer ici à l'avance
provoquerait un ``RuntimeWarning`` de ``runpy``.
"""

from typing import Any

from hmm_crypto.data.cleaning import clean_ohlcv
from hmm_crypto.data.loader import load_raw_ohlcv
from hmm_crypto.data.validation import ValidationReport, validate_ohlcv

_LAZY_INTEGRITY = frozenset({"ManifestMismatchError", "build_manifest", "verify_manifest"})

__all__ = [
    "ManifestMismatchError",
    "ValidationReport",
    "build_manifest",
    "clean_ohlcv",
    "load_raw_ohlcv",
    "validate_ohlcv",
    "verify_manifest",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_INTEGRITY:
        from hmm_crypto.data import integrity

        return getattr(integrity, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
