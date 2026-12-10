"""Découpage chronologique et standardisation sans fuite d'information.

Apprentissage ≤ ``fit_end`` < validation ≤ ``validation_end`` < test. Le
``StandardScaler`` est ajusté **uniquement** sur l'apprentissage, puis appliqué
tel quel à la validation et au test (comme dans le notebook, cellule 71).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

from hmm_crypto.config import SplitConfig

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ChronologicalSplit:
    """Observations brutes (Y) et standardisées (X) des trois périodes."""

    y_fit: pd.DataFrame
    y_val: pd.DataFrame
    y_test: pd.DataFrame
    scaler: StandardScaler

    def transform(self, y: pd.DataFrame) -> FloatArray:
        return np.asarray(self.scaler.transform(y), dtype=np.float64)

    @property
    def x_fit(self) -> FloatArray:
        return self.transform(self.y_fit)

    @property
    def x_val(self) -> FloatArray:
        return self.transform(self.y_val)

    @property
    def x_test(self) -> FloatArray:
        return self.transform(self.y_test)

    @property
    def y_all(self) -> pd.DataFrame:
        """Séquence complète, chronologique et continue (fit + val + test)."""
        return pd.concat([self.y_fit, self.y_val, self.y_test])

    @property
    def x_all(self) -> FloatArray:
        return self.transform(self.y_all)

    @property
    def feature_names(self) -> list[str]:
        return list(self.y_fit.columns)


def chronological_split(y: pd.DataFrame, splits: SplitConfig) -> ChronologicalSplit:
    """Découpe Y en apprentissage / validation / test et ajuste le scaler sur l'apprentissage."""
    if not y.index.is_monotonic_increasing:
        raise ValueError("Y doit être trié chronologiquement")
    fit_end = pd.Timestamp(splits.fit_end)
    val_end = pd.Timestamp(splits.validation_end)

    y_fit = y.loc[y.index <= fit_end]
    y_val = y.loc[(y.index > fit_end) & (y.index <= val_end)]
    y_test = y.loc[y.index > val_end]
    for name, part in (("apprentissage", y_fit), ("validation", y_val), ("test", y_test)):
        if part.empty:
            raise ValueError(f"Période de {name} vide : vérifier les dates de la configuration")

    scaler = StandardScaler().fit(y_fit)
    return ChronologicalSplit(y_fit=y_fit, y_val=y_val, y_test=y_test, scaler=scaler)
