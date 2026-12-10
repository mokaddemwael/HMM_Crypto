"""Mesures de risque prédictives (VaR, ES) et leur validation (backtesting de VaR).

**VaR HMM à 1 jour.** Sachant F_{t-1}, le log-rendement du jour t suit le mélange

    r_t | F_{t-1} ~ Σ_k P(S_t = k | F_{t-1}) · N(m_k, s_k²),

dont on calcule exactement le quantile (résolution numérique de F(x) = p) et l'ES
(formule fermée pour un mélange de gaussiennes). Pas de fuite : seule ``pred_k``
est utilisée.

**Validation.** Un « dépassement » a lieu quand la perte dépasse la VaR. Pour une
VaR correcte au niveau 1 - p, les dépassements sont i.i.d. de Bernoulli(p) :

- test de Kupiec (1995) : la fréquence observée vaut-elle p ?
- test de Christoffersen (1998) : les dépassements sont-ils indépendants (pas de
  grappes) ?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import xlogy
from scipy.stats import chi2, norm

FloatArray = NDArray[np.float64]


def mixture_var_es(
    weights: FloatArray, means: FloatArray, sds: FloatArray, tail_prob: float
) -> tuple[float, float]:
    """VaR et ES (pertes positives, mêmes unités que ``means``) d'un mélange gaussien."""
    if not 0 < tail_prob < 1:
        raise ValueError("tail_prob doit être dans ]0, 1[")
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()

    def cdf_gap(x: float) -> float:
        return float(np.sum(w * norm.cdf((x - means) / sds)) - tail_prob)

    lo = float(np.min(means - 12 * sds))
    hi = float(np.max(means + 12 * sds))
    q = float(brentq(cdf_gap, lo, hi, xtol=1e-12))
    z = (q - means) / sds
    tail_mean = float(np.sum(w * (means * norm.cdf(z) - sds * norm.pdf(z)))) / tail_prob
    return -q, -tail_mean


def predictive_var(
    pred: pd.DataFrame, means: FloatArray, sds: FloatArray, tail_prob: float
) -> pd.DataFrame:
    """VaR et ES du jour t à partir de P(S_t | F_{t-1}) (une ligne par date)."""
    out = [mixture_var_es(row, means, sds, tail_prob) for row in pred.to_numpy()]
    return pd.DataFrame(out, index=pred.index, columns=["VaR", "ES"])


def rolling_gaussian_var(returns: pd.Series, window: int, tail_prob: float) -> pd.Series:
    """VaR gaussienne sur une fenêtre glissante passée (moyenne et écart-type jusqu'à t-1)."""
    past = returns.shift(1).rolling(window, min_periods=window)
    return pd.Series(-(past.mean() + past.std() * norm.ppf(tail_prob)), index=returns.index)


def rolling_historical_var(returns: pd.Series, window: int, tail_prob: float) -> pd.Series:
    """VaR historique : quantile empirique des ``window`` derniers jours (jusqu'à t-1)."""
    return -returns.shift(1).rolling(window, min_periods=window).quantile(tail_prob)


def kupiec_pof(hits: NDArray[np.bool_], tail_prob: float) -> dict[str, float]:
    """Test de couverture inconditionnelle (proportion of failures), LR ~ χ²(1)."""
    h = np.asarray(hits, dtype=bool)
    n, x = len(h), int(h.sum())
    if n == 0:
        raise ValueError("Aucune observation")
    rate = x / n
    ll_null = xlogy(n - x, 1 - tail_prob) + xlogy(x, tail_prob)
    ll_alt = xlogy(n - x, 1 - rate) + xlogy(x, rate)
    lr = float(-2 * (ll_null - ll_alt))
    return {
        "n": float(n),
        "depassements": float(x),
        "taux": rate,
        "attendu": tail_prob,
        "lr_kupiec": lr,
        "p_value_kupiec": float(chi2.sf(lr, 1)),
    }


def christoffersen_independence(hits: NDArray[np.bool_]) -> dict[str, float]:
    """Test d'indépendance des dépassements (chaîne de Markov d'ordre 1), LR ~ χ²(1)."""
    h = np.asarray(hits, dtype=int)
    prev, cur = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    total = n00 + n01 + n10 + n11
    pi = (n01 + n11) / total if total else 0.0
    ll_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_alt = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr = float(max(-2 * (ll_null - ll_alt), 0.0))
    return {"lr_christoffersen": lr, "p_value_christoffersen": float(chi2.sf(lr, 1))}


def var_backtest(returns: pd.Series, var: pd.Series, tail_prob: float) -> dict[str, float]:
    """Dépassements r_t < -VaR_t, puis tests de Kupiec et de Christoffersen."""
    frame = pd.concat({"r": returns, "var": var}, axis=1).dropna()
    hits = (frame["r"] < -frame["var"]).to_numpy()
    return {
        **kupiec_pof(hits, tail_prob),
        **christoffersen_independence(hits),
        "var_moyenne": float(frame["var"].mean()),
    }
