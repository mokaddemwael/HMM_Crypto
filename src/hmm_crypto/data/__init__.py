"""Couche données : lecture en lecture seule, validation OHLCV et intégrité."""

from hmm_crypto.data.integrity import ManifestMismatchError, build_manifest, verify_manifest
from hmm_crypto.data.loader import load_raw_ohlcv
from hmm_crypto.data.validation import ValidationReport, validate_ohlcv

__all__ = [
    "ManifestMismatchError",
    "ValidationReport",
    "build_manifest",
    "load_raw_ohlcv",
    "validate_ohlcv",
    "verify_manifest",
]
