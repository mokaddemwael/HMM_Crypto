"""Regroupement des états du HMM en trois macro-régimes nommés par le sujet :
**haussier**, **baissier** et **panique** (forte volatilité).

Règle fixée *a priori* et calculée sur l'apprentissage uniquement :

1. seuil de panique = quantile 75 % de la volatilité 30 jours observée sur
   l'apprentissage (« le quart des périodes les plus agitées ») ;
2. un état dont la volatilité 30 jours typique dépasse ce seuil est « panique » ;
3. sinon, il est « haussier » si son rendement moyen est > 0, « baissier » sinon.

Sans variable de volatilité 30 jours, l'écart-type du rendement de l'état est
comparé à l'écart-type des rendements de l'apprentissage.

Les probabilités d'un macro-régime sont la somme de celles de ses états.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hmm_crypto.features import LOG_VOLATILITY, RETURN

MACRO_NAMES: tuple[str, str, str] = ("haussier", "baissier", "panique")
BULL, BEAR, PANIC = 0, 1, 2
PANIC_QUANTILE = 0.75


def panic_threshold(y_fit: pd.DataFrame, quantile: float = PANIC_QUANTILE) -> float:
    """Seuil de volatilité (unités d'origine, % par jour) calculé sur l'apprentissage."""
    if LOG_VOLATILITY in y_fit.columns:
        return float(np.expm1(y_fit[LOG_VOLATILITY]).quantile(quantile))
    return float(y_fit[RETURN].std(ddof=1))


def macro_mapping(regimes: pd.DataFrame, threshold: float) -> list[int]:
    """Macro-régime de chaque état à partir de :func:`regime_table`."""
    if LOG_VOLATILITY in regimes.columns:
        vol = np.expm1(regimes[LOG_VOLATILITY].to_numpy())
    else:
        vol = regimes["volatilite_rendement"].to_numpy()
    mean = regimes[RETURN].to_numpy()
    return [
        PANIC if vol[k] > threshold else (BULL if mean[k] > 0 else BEAR)
        for k in range(len(regimes))
    ]
