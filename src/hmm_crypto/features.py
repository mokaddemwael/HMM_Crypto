"""Variables d'observation du HMM.

Reprise fidèle des cellules 10, 54 et 71 du notebook de l'équipe :

- ``Rendement`` : rendement logarithmique Close/Close, en %, ``100 ln(C_t / C_{t-1})`` ;
- ``Log_Amplitude`` : ``ln(1 + 100 ln(H_t / L_t))`` ;
- ``Variation_LogVolume`` : ``ln(1 + V_t) - ln(1 + V_{t-1})`` ;
- ``Log_Volatilite_30j`` (option) : ``ln(1 + écart-type des 30 derniers rendements)`` ;
- ``RSI`` et ``MACD_pct`` (option, indicateurs techniques cités par le sujet).

**Causalité.** Chaque variable de la date t n'utilise que des données connues à la
clôture de t (rendements passés et du jour, fenêtres glissantes vers le passé).
Le test ``tests/test_features.py`` le vérifie en modifiant le futur.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from hmm_crypto.indicators import macd, rsi

RETURN = "Rendement"
LOG_RANGE = "Log_Amplitude"
LOG_VOLUME_CHANGE = "Variation_LogVolume"
LOG_VOLATILITY = "Log_Volatilite_30j"

RSI_FEATURE = "RSI"
MACD_PCT_FEATURE = "MACD_pct"

BASE_FEATURES: tuple[str, ...] = (RETURN, LOG_RANGE, LOG_VOLUME_CHANGE)
FEATURES_WITH_VOLATILITY: tuple[str, ...] = (*BASE_FEATURES, LOG_VOLATILITY)


def ohlc_variables(frame: pd.DataFrame) -> pd.DataFrame:
    """Variables OHLC de la cellule 10 du notebook (en %, échelle logarithmique)."""
    o, h, low, c = (frame[col] for col in ("Open", "High", "Low", "Close"))
    out = pd.DataFrame(index=frame.index)
    out["R_Open_Open"] = 100 * np.log(o / o.shift(1))
    out["R_High_High"] = 100 * np.log(h / h.shift(1))
    out["R_Low_Low"] = 100 * np.log(low / low.shift(1))
    out["R_Close_Close"] = 100 * np.log(c / c.shift(1))
    out["R_Open_Close"] = 100 * np.log(c / o)
    out["Excursion_Open_High"] = 100 * np.log(h / o)
    out["Excursion_Open_Low"] = 100 * np.log(low / o)
    out["Amplitude_High_Low"] = 100 * np.log(h / low)
    out["Gap"] = 100 * np.log(o / c.shift(1))
    out["Volatilite_Parkinson"] = 100 * np.log(h / low) / np.sqrt(4 * np.log(2))
    return out


def macd_percent(close: pd.Series, fast: int = 12, slow: int = 26) -> pd.Series:
    """MACD exprimé en % de l'EMA lente (« PPO ») : 100 (EMA_fast - EMA_slow) / EMA_slow.

    Le MACD brut est en dollars : il croît avec le niveau du prix, donc n'est pas
    stationnaire. Divisé par l'EMA lente, il devient comparable entre 2018 et 2026.
    """
    frame = macd(close, fast=fast, slow=slow)
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    return (100 * frame["MACD"] / ema_slow).rename(MACD_PCT_FEATURE)


def hmm_observations(
    clean: pd.DataFrame,
    with_volatility: bool = True,
    volatility_window: int = 30,
    extra: Sequence[str] = (),
    rsi_window: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
) -> pd.DataFrame:
    """Matrice d'observations Y (une ligne par jour, sans valeur manquante).

    ``clean`` doit être trié par date et sans doublon (sortie de ``clean_ohlcv``).
    Les premières lignes, incomplètes à cause des décalages et de la fenêtre
    glissante, sont retirées.
    """
    if not clean.index.is_monotonic_increasing or not clean.index.is_unique:
        raise ValueError("Série non triée ou avec doublons : nettoyer d'abord les données")

    ohlc = ohlc_variables(clean)
    y = pd.DataFrame(index=clean.index)
    y[RETURN] = ohlc["R_Close_Close"]
    y[LOG_RANGE] = np.log1p(ohlc["Amplitude_High_Low"])
    y[LOG_VOLUME_CHANGE] = np.log1p(clean["Volume"]).diff()
    columns = BASE_FEATURES
    if with_volatility:
        rolling_std = y[RETURN].rolling(window=volatility_window, min_periods=volatility_window)
        y[LOG_VOLATILITY] = np.log1p(rolling_std.std())
        columns = FEATURES_WITH_VOLATILITY
    for name in extra:
        if name == RSI_FEATURE:
            y[RSI_FEATURE] = rsi(clean["Close"], rsi_window)
        elif name == MACD_PCT_FEATURE:
            y[MACD_PCT_FEATURE] = macd_percent(clean["Close"], macd_fast, macd_slow)
        else:
            raise ValueError(f"Variable supplémentaire inconnue : {name!r}")
    columns = (*columns, *extra)

    y = y[list(columns)].replace([np.inf, -np.inf], np.nan).dropna()
    y.index.name = "Date"
    return y
