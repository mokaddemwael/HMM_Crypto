r"""Chapitre 1 : les log-rendements se comportent-ils comme des accroissements browniens ?

Sous le modèle de Black-Scholes, :math:`\ln S_{t+1} - \ln S_t = (\mu - \sigma^2/2) + \sigma
(W_{t+1} - W_t)` : accroissements **gaussiens**, **indépendants** et **stationnaires**,
de variance proportionnelle au pas de temps. On teste chacune de ces propriétés :

- normalité : Jarque-Bera (asymétrie et kurtosis) ;
- indépendance : Ljung-Box sur les rendements (dépendance linéaire) et sur leurs
  carrés (dépendance de la volatilité, *volatility clustering*) ;
- variance proportionnelle au temps : ratio de variance de Lo & MacKinlay (1988),
  VR(q) = Var(r_t + ... + r_{t-q+1}) / (q Var(r_t)), égal à 1 pour une marche
  aléatoire ; la statistique z* est robuste à l'hétéroscédasticité.

Si la normalité est rejetée globalement mais beaucoup moins **dans chaque régime**,
c'est un argument pour le modèle à changement de régime (mélange de gaussiennes).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import jarque_bera, kurtosis, norm, skew
from statsmodels.stats.diagnostic import acorr_ljungbox


def normality(x: pd.Series | NDArray[np.float64]) -> dict[str, float]:
    """Moments et test de Jarque-Bera (H0 : loi normale)."""
    values = np.asarray(x, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 8:
        raise ValueError("Au moins 8 observations sont nécessaires")
    jb = jarque_bera(values)
    return {
        "n": float(len(values)),
        "moyenne": float(values.mean()),
        "ecart_type": float(values.std(ddof=1)),
        "asymetrie": float(skew(values, bias=False)),
        "kurtosis_excedentaire": float(kurtosis(values, fisher=True, bias=False)),
        "jarque_bera": float(jb.statistic),
        "p_value_jb": float(jb.pvalue),
    }


def ljung_box(x: pd.Series, lags: Sequence[int] = (5, 10, 20)) -> pd.DataFrame:
    """Ljung-Box sur r_t et sur r_t² (H0 : pas d'autocorrélation jusqu'au retard h)."""
    values = pd.Series(np.asarray(x, dtype=np.float64)).dropna()
    rows = []
    for name, series in (("rendements", values), ("rendements_carres", values**2)):
        res = acorr_ljungbox(series - series.mean(), lags=list(lags), return_df=True)
        for lag, row in res.iterrows():
            rows.append(
                {
                    "serie": name,
                    "retard": int(lag),
                    "statistique": float(row["lb_stat"]),
                    "p_value": float(row["lb_pvalue"]),
                }
            )
    return pd.DataFrame(rows).set_index(["serie", "retard"])


def variance_ratio(x: pd.Series | NDArray[np.float64], q: int) -> dict[str, float]:
    """Ratio de variance de Lo & MacKinlay avec sommes chevauchantes.

    Renvoie VR(q), la statistique z sous homoscédasticité et z* robuste à
    l'hétéroscédasticité, avec la p-value bilatérale de z*.
    """
    values = np.asarray(x, dtype=np.float64)
    values = values[np.isfinite(values)]
    t = len(values)
    if q < 2 or t <= 2 * q:
        raise ValueError("Il faut q >= 2 et au moins 2q observations")
    dev = values - values.mean()
    var_1 = float(np.sum(dev**2) / (t - 1))
    sums = np.convolve(dev, np.ones(q), mode="valid")  # sommes de q écarts consécutifs
    m = q * (t - q + 1) * (1 - q / t)
    var_q = float(np.sum(sums**2) / m)
    vr = var_q / var_1

    theta_homo = 2 * (2 * q - 1) * (q - 1) / (3 * q)
    denom = float(np.sum(dev**2)) ** 2
    theta_het = 0.0
    for j in range(1, q):
        delta_j = t * float(np.sum(dev[j:] ** 2 * dev[:-j] ** 2)) / denom
        theta_het += (2 * (q - j) / q) ** 2 * delta_j
    z_homo = (vr - 1) * np.sqrt(t / theta_homo)
    z_het = (vr - 1) * np.sqrt(t / theta_het)
    return {
        "q": float(q),
        "variance_ratio": vr,
        "z_homoscedastique": float(z_homo),
        "z_robuste": float(z_het),
        "p_value_robuste": float(2 * norm.sf(abs(z_het))),
    }


def variance_ratio_table(
    x: pd.Series | NDArray[np.float64], horizons: Sequence[int] = (2, 5, 10, 20)
) -> pd.DataFrame:
    return pd.DataFrame([variance_ratio(x, q) for q in horizons]).set_index("q")


def regime_normality(x: pd.Series, path: NDArray[np.int64]) -> pd.DataFrame:
    """Jarque-Bera dans chaque régime (régimes donnés par un chemin d'états)."""
    values = np.asarray(x, dtype=np.float64)
    if len(values) != len(path):
        raise ValueError("x et path doivent avoir la même longueur")
    rows = []
    for state in np.unique(path):
        sub = values[path == state]
        if len(sub) >= 8:
            rows.append({"etat": int(state), **normality(sub)})
    return pd.DataFrame(rows).set_index("etat")
