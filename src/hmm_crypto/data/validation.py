"""Contrôles de qualité des données OHLCV.

La validation **diagnostique** sans rien modifier. Elle reprend les règles
d'admissibilité du notebook de l'équipe (date unique, cours strictement positifs,
volume non négatif, bougie cohérente, valeurs finies) et ajoute le contrôle des
jours manquants : les cryptomonnaies cotent 7 jours sur 7, donc chaque jour
calendaire de la période doit être présent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from hmm_crypto.data.loader import REQUIRED_COLUMNS

_PRICE_COLUMNS = ("Open", "High", "Low", "Close")


@dataclass(frozen=True)
class ValidationReport:
    """Résultat de la validation d'une série OHLCV.

    ``admissible`` est un masque booléen aligné sur les lignes d'entrée : il indique
    les observations utilisables, sans les supprimer de la source.
    """

    ticker: str
    n_rows: int
    issues: dict[str, int]
    missing_days: tuple[date, ...]
    admissible: pd.Series = field(repr=False)

    @property
    def n_admissible(self) -> int:
        return int(self.admissible.sum())

    @property
    def is_clean(self) -> bool:
        return not any(self.issues.values()) and not self.missing_days

    def summary(self) -> str:
        lines = [f"{self.ticker} : {self.n_admissible}/{self.n_rows} lignes admissibles"]
        lines += [f"  - {name} : {count}" for name, count in self.issues.items() if count]
        if self.missing_days:
            lines.append(f"  - jours calendaires manquants : {len(self.missing_days)}")
        return "\n".join(lines)


def validate_ohlcv(
    frame: pd.DataFrame,
    ticker: str,
    start: date | None = None,
    end_inclusive: date | None = None,
) -> ValidationReport:
    """Valide une série OHLCV indexée par date, sans la modifier."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing_cols:
        raise ValueError(f"{ticker} : colonnes absentes {missing_cols}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError(f"{ticker} : l'index doit être un DatetimeIndex")

    index = frame.index
    prices = frame[list(_PRICE_COLUMNS)]
    volume = frame["Volume"]
    values = frame[list(REQUIRED_COLUMNS)].to_numpy(dtype="float64")

    bad_date = pd.Series(index.isna(), index=index)
    duplicated = pd.Series(index.duplicated(keep=False), index=index) & ~bad_date
    non_finite = pd.Series(~np.isfinite(values).all(axis=1), index=index)
    non_positive_price = (prices <= 0).any(axis=1)
    negative_volume = volume < 0
    high = frame["High"]
    low = frame["Low"]
    incoherent_candle = (
        (high < frame[["Open", "Close", "Low"]].max(axis=1))
        | (low > frame[["Open", "Close", "High"]].min(axis=1))
    ) & ~non_finite

    out_of_period = pd.Series(False, index=index)
    if start is not None:
        out_of_period |= index < pd.Timestamp(start)
    if end_inclusive is not None:
        out_of_period |= index > pd.Timestamp(end_inclusive)
    out_of_period &= ~bad_date

    checks = {
        "date illisible": bad_date,
        "date dupliquée": duplicated,
        "valeur non finie (NaN/inf)": non_finite,
        "cours <= 0": non_positive_price,
        "volume < 0": negative_volume,
        "bougie incohérente (High/Low)": incoherent_candle,
        "hors période": out_of_period,
    }
    invalid = pd.Series(False, index=index)
    for mask in checks.values():
        invalid |= mask.fillna(True)

    missing: tuple[date, ...] = ()
    valid_dates = index[~bad_date.to_numpy()]
    if len(valid_dates):
        lo = pd.Timestamp(start) if start else valid_dates.min()
        hi = pd.Timestamp(end_inclusive) if end_inclusive else valid_dates.max()
        expected = pd.date_range(lo, hi, freq="D")
        missing = tuple(d.date() for d in expected.difference(valid_dates))

    return ValidationReport(
        ticker=ticker,
        n_rows=len(frame),
        issues={name: int(mask.sum()) for name, mask in checks.items()},
        missing_days=missing,
        admissible=~invalid,
    )
