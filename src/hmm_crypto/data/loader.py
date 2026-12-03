"""Lecture des CSV bruts produits par ``collecte_donnees.py``.

Le format attendu est celui écrit par le script de collecte de l'équipe :
``data/raw/<TICKER>_1d.csv``, index ``Date`` et colonnes OHLCV de yfinance.
Les fichiers bruts ne sont **jamais** modifiés : on renvoie une copie typée.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hmm_crypto.config import ProjectConfig

REQUIRED_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")
_NUMERIC_COLUMNS: tuple[str, ...] = (*REQUIRED_COLUMNS, "Adj Close")


def raw_csv_path(config: ProjectConfig, ticker: str) -> Path:
    """Chemin du CSV brut d'un actif déclaré dans la configuration."""
    if ticker not in config.data.assets:
        raise KeyError(f"Actif non déclaré dans la configuration : {ticker!r}")
    return config.data.raw_dir / f"{ticker}_{config.data.frequency}.csv"


def load_raw_ohlcv(config: ProjectConfig, ticker: str) -> pd.DataFrame:
    """Charge le CSV brut d'un actif, sans nettoyage.

    - les dates sont converties en ``DatetimeIndex`` naïf normalisé (UTC → sans fuseau) ;
    - les colonnes numériques non convertibles deviennent ``NaN`` (signalées ensuite
      par :func:`hmm_crypto.data.validation.validate_ohlcv`, jamais corrigées ici) ;
    - l'ordre et les doublons d'origine sont conservés pour que la validation les voie.
    """
    path = raw_csv_path(config, ticker)
    if not path.is_file():
        raise FileNotFoundError(f"{path} absent : lancer d'abord `python collecte_donnees.py`")

    frame = pd.read_csv(path)
    if "Date" not in frame.columns:
        raise ValueError(f"{path.name} : colonne « Date » absente")
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} : colonnes obligatoires absentes {missing}")

    dates = pd.to_datetime(frame["Date"], errors="coerce", utc=True)
    frame.index = pd.DatetimeIndex(dates.dt.tz_convert(None).dt.normalize(), name="Date")
    frame = frame.drop(columns="Date")

    for col in _NUMERIC_COLUMNS:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    return frame
