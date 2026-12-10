"""Règles de position. Chaque fonction renvoie ``position[t]`` décidée en t-1.

- ``pred`` (colonnes ``pred_k``) vaut déjà P(S_t = k | F_{t-1}) : utilisable tel quel ;
- les indicateurs techniques de la date t utilisent la clôture de t : on les
  **décale d'un jour** (``shift(1)``) avant de décider.

Toutes les stratégies sont *long only* (0 ou 1) : la vente à découvert de crypto
a un coût de financement que ce backtest ne modélise pas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def buy_and_hold(index: pd.Index) -> pd.Series:
    return pd.Series(1.0, index=index, name="position")


def hmm_expected_return(
    pred: pd.DataFrame, state_mean_returns: NDArray[np.float64], threshold: float = 0.0
) -> pd.Series:
    """Long si le rendement attendu sous la loi prédite des régimes dépasse le seuil.

    E[r_t | F_{t-1}] = sum_k P(S_t = k | F_{t-1}) * mu_k  (mu_k : rendement moyen de
    l'état k, en % log journalier). Cohérent avec la convention ``pred_k``.
    """
    if pred.shape[1] != len(state_mean_returns):
        raise ValueError("Une colonne pred_k par état est attendue")
    expected = pred.to_numpy() @ np.asarray(state_mean_returns, dtype=np.float64)
    return pd.Series((expected > threshold).astype(float), index=pred.index, name="position")


def macd_trend(macd_frame: pd.DataFrame) -> pd.Series:
    """Long quand la ligne MACD de la veille est au-dessus de son signal."""
    above = macd_frame["MACD"] > macd_frame["MACD_signal"]
    return above.shift(1, fill_value=False).astype(float).rename("position")


def rsi_mean_reversion(
    rsi_values: pd.Series, lower: float = 30.0, upper: float = 70.0
) -> pd.Series:
    """Achat quand le RSI de la veille passe sous ``lower`` (survente), sortie au-dessus
    de ``upper`` (surachat) ; entre les deux, on garde la position précédente."""
    prev = rsi_values.shift(1).to_numpy()
    out = np.zeros(len(prev))
    held = 0.0
    for t, value in enumerate(prev):
        if not np.isnan(value):
            if value < lower:
                held = 1.0
            elif value > upper:
                held = 0.0
        out[t] = held
    return pd.Series(out, index=rsi_values.index, name="position")


def combine_and(*positions: pd.Series) -> pd.Series:
    """Long seulement si toutes les règles sont longues (filtre de confirmation)."""
    frame = pd.concat(positions, axis=1)
    return frame.min(axis=1).rename("position")


def macro_regime_long(pred_macro: pd.DataFrame, bull: int = 0) -> pd.Series:
    """Long si le macro-régime le plus probable demain (sachant F_{t-1}) est haussier."""
    best = pred_macro.to_numpy().argmax(axis=1)
    return pd.Series((best == bull).astype(float), index=pred_macro.index, name="position")


def macro_regime_avoid_panic(pred_macro: pd.DataFrame, panic: int = 2) -> pd.Series:
    """Long sauf si le macro-régime le plus probable demain est « panique »."""
    best = pred_macro.to_numpy().argmax(axis=1)
    return pd.Series((best != panic).astype(float), index=pred_macro.index, name="position")
