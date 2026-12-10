"""Indicateurs techniques classiques : RSI (Wilder) et MACD (Appel).

Les deux sont **causaux** : la valeur à la date t n'utilise que les clôtures
jusqu'à t (moyennes exponentielles récursives, ``adjust=False``). Pour décider
d'une position détenue pendant le jour t, il faut donc utiliser la valeur de
t-1 (voir :mod:`hmm_crypto.backtest.strategies`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index de Wilder, entre 0 et 100.

    RSI = 100 - 100 / (1 + RS), RS = moyenne des hausses / moyenne des baisses,
    les moyennes étant lissées à la Wilder (EMA de paramètre alpha = 1/window).
    """
    if window < 2:
        raise ValueError("window doit être >= 2")
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        value = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    # Aucune baisse sur la fenêtre : RSI = 100 (ou 50 si le prix est resté plat).
    flat = (avg_loss == 0) & avg_gain.notna()
    value = value.where(~flat, np.where(avg_gain > 0, 100.0, 50.0))
    return value.rename("RSI")


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD = EMA_fast - EMA_slow ; signal = EMA_signal(MACD) ; histogramme = différence."""
    if not 0 < fast < slow or signal < 1:
        raise ValueError("Paramètres MACD invalides : il faut 0 < fast < slow et signal >= 1")
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"MACD": line, "MACD_signal": sig, "MACD_hist": line - sig})
