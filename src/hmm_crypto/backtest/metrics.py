"""Mesures de performance et de risque d'une stratégie.

Toutes les mesures sont calculées sur les rendements **nets** journaliers
(après frais et glissement), annualisées avec ``periods_per_year`` (365 pour la
crypto, qui cote tous les jours).

Le *Sharpe ratio dégonflé* (Deflated Sharpe Ratio, Bailey & López de Prado,
2014) corrige le biais de sélection : quand on essaie N stratégies (ou N seuils)
et qu'on garde la meilleure, son Sharpe est mécaniquement gonflé. La DSR donne la
probabilité que le vrai Sharpe soit positif compte tenu de ces N essais, de la
longueur de l'échantillon et de la non-normalité des rendements.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def max_drawdown(values: pd.Series) -> float:
    """Plus forte baisse depuis un plus haut (nombre négatif, ex. -0,35 = -35 %)."""
    peak = values.cummax()
    return float((values / peak - 1.0).min())


def sharpe_per_period(net: pd.Series) -> float:
    std = float(net.std(ddof=1))
    return float(net.mean()) / std if std > 0 else 0.0


def probabilistic_sharpe(net: pd.Series, benchmark_sr: float = 0.0) -> float:
    """P(vrai Sharpe > benchmark) (Bailey & López de Prado, 2012), Sharpe non annualisé."""
    n = len(net)
    if n < 3:
        return float("nan")
    sr = sharpe_per_period(net)
    g3 = float(skew(net, bias=False))
    g4 = float(kurtosis(net, fisher=False, bias=False))  # kurtosis non excédentaire
    denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2
    if denom <= 0:
        return float("nan")
    return float(norm.cdf((sr - benchmark_sr) * np.sqrt(n - 1) / np.sqrt(denom)))


def expected_max_sharpe(trial_sharpes: Sequence[float]) -> float:
    """Sharpe maximal attendu sous H0 (vrai Sharpe nul) parmi N essais."""
    n = len(trial_sharpes)
    if n < 2:
        return 0.0
    sd = float(np.std(trial_sharpes, ddof=1))
    quantiles = (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e))
    return sd * float(quantiles)


def deflated_sharpe(net: pd.Series, trial_sharpes: Sequence[float]) -> float:
    """DSR = PSR avec comme référence le meilleur Sharpe attendu par hasard sur N essais."""
    return probabilistic_sharpe(net, expected_max_sharpe(trial_sharpes))


def performance(bt: pd.DataFrame, periods_per_year: int = 365) -> dict[str, float]:
    """Tableau de bord d'un backtest (sortie de :func:`run_backtest`), sur sa période."""
    net = bt["gain_net"]
    n = len(net)
    if n < 2:
        raise ValueError("Au moins 2 jours sont nécessaires")
    values = (1.0 + net).cumprod()
    total = float(values.iloc[-1] - 1.0)
    years = n / periods_per_year
    cagr = float((1.0 + total) ** (1.0 / years) - 1.0) if total > -1 else -1.0
    vol = float(net.std(ddof=1) * np.sqrt(periods_per_year))
    downside = float(np.sqrt(np.mean(np.minimum(net, 0.0) ** 2)) * np.sqrt(periods_per_year))
    mdd = max_drawdown(pd.concat([pd.Series([1.0]), values], ignore_index=True))
    active = net[bt["position"] != 0]
    return {
        "rendement_total": total,
        "rendement_annualise": cagr,
        "volatilite_annualisee": vol,
        "sharpe": sharpe_per_period(net) * np.sqrt(periods_per_year),
        "sortino": float(net.mean() * periods_per_year / downside) if downside > 0 else 0.0,
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
        "taux_gain": float((active > 0).mean()) if len(active) else float("nan"),
        "exposition_moyenne": float(bt["position"].abs().mean()),
        "nb_transactions": float((bt["rotation"] > 0).sum()),
        "couts_totaux": float(bt["cout"].sum()),
        "psr": probabilistic_sharpe(net),
        "nb_jours": float(n),
    }
