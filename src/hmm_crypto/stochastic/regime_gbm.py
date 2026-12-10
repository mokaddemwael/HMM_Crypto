r"""Chapitres 5 et 6 : mouvement brownien géométrique à changement de régime.

**Modèle.** :math:`Z` est la chaîne de Markov du HMM (pas d'un jour) et

.. math:: dS_t = \mu_{Z_t} S_t\,dt + \sigma_{Z_t} S_t\,dW_t .

**Itô (chapitre 5).** Avec :math:`f(x) = \ln x`, :math:`f'(x) = 1/x`,
:math:`f''(x) = -1/x^2` et :math:`d\langle S\rangle_t = \sigma^2 S_t^2 dt` :

.. math:: d\ln S_t = (\mu_{Z_t} - \tfrac12 \sigma_{Z_t}^2)\,dt + \sigma_{Z_t}\,dW_t,

donc, dans un régime constant sur [t, t+h], le log-rendement est exactement
:math:`\mathcal N((\mu-\sigma^2/2)h, \sigma^2 h)`. C'est ce qui relie le HMM gaussien
sur les log-rendements à ce modèle : un état de moyenne m_k et d'écart-type s_k
(par jour) correspond à :math:`\sigma_k = s_k` et :math:`\mu_k = m_k + s_k^2/2`
(correction d'Itô).

**Variation quadratique.** :math:`\langle \ln S\rangle_T = \int_0^T \sigma_{Z_t}^2 dt`,
limite de :math:`\sum (\Delta \ln S)^2` quand le pas tend vers 0.

**Schémas (chapitre 6).** Avec les **mêmes** accroissements browniens :

- solution exacte : :math:`S_{n+1} = S_n \exp((\mu - \sigma^2/2) h + \sigma \Delta W_n)` ;
- Euler-Maruyama : :math:`S_{n+1} = S_n (1 + \mu h + \sigma \Delta W_n)`,
  d'ordre fort 1/2 et d'ordre faible 1.

Unités : temps en jours, μ et σ journaliers, rendements en décimal (0,01 = 1 %).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from hmm_crypto.hmm.gaussian_hmm import fit_gaussian_hmm

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class RegimeSwitchingGBM:
    mu: FloatArray  # dérive journalière de dS/S
    sigma: FloatArray  # volatilité journalière
    transmat: FloatArray
    startprob: FloatArray

    def __post_init__(self) -> None:
        k = len(self.mu)
        if (
            self.sigma.shape != (k,)
            or self.transmat.shape != (k, k)
            or self.startprob.shape != (k,)
        ):
            raise ValueError("Dimensions incohérentes")
        if (self.sigma <= 0).any():
            raise ValueError("Les volatilités doivent être > 0")
        if not np.allclose(self.transmat.sum(axis=1), 1.0) or (self.transmat < 0).any():
            raise ValueError("transmat doit être stochastique")
        if not np.isclose(self.startprob.sum(), 1.0):
            raise ValueError("startprob doit sommer à 1")

    @property
    def n_states(self) -> int:
        return len(self.mu)

    @property
    def log_drift(self) -> FloatArray:
        """Moyenne journalière du log-rendement : μ - σ²/2 (Itô)."""
        return np.asarray(self.mu - 0.5 * self.sigma**2, dtype=np.float64)

    @classmethod
    def from_log_return_moments(
        cls,
        mean_log_pct: Sequence[float] | FloatArray,
        sd_log_pct: Sequence[float] | FloatArray,
        transmat: FloatArray,
        startprob: FloatArray,
    ) -> RegimeSwitchingGBM:
        """Depuis les moments par état des log-rendements journaliers en %."""
        m = np.asarray(mean_log_pct, dtype=np.float64) / 100
        s = np.asarray(sd_log_pct, dtype=np.float64) / 100
        return cls(
            mu=m + 0.5 * s**2,
            sigma=s,
            transmat=np.asarray(transmat, dtype=np.float64),
            startprob=np.asarray(startprob, dtype=np.float64),
        )

    @classmethod
    def from_regime_table(
        cls, table: pd.DataFrame, transmat: FloatArray, startprob: FloatArray
    ) -> RegimeSwitchingGBM:
        """Depuis :func:`hmm_crypto.hmm.gaussian_hmm.regime_table` (loi marginale du
        rendement dans chaque état : une marginale de gaussienne est gaussienne)."""
        return cls.from_log_return_moments(
            table["Rendement"].to_numpy(),
            table["volatilite_rendement"].to_numpy(),
            transmat,
            startprob,
        )


@dataclass(frozen=True)
class Simulation:
    regimes: IntArray  # (n_paths, n_days)
    exact: FloatArray  # (n_paths, n_steps + 1) solution exacte
    euler: FloatArray  # (n_paths, n_steps + 1) schéma d'Euler-Maruyama
    log_increments: FloatArray  # (n_paths, n_steps) accroissements exacts de ln S
    step: float  # pas h en jours


def simulate_chain(
    transmat: FloatArray,
    first_dist: FloatArray,
    n_days: int,
    n_paths: int,
    rng: np.random.Generator,
) -> IntArray:
    """Trajectoires de la chaîne : Z_1 ~ first_dist, puis Z_{n+1} | Z_n ~ A[Z_n, :]."""
    cum = np.cumsum(transmat, axis=1)
    cum[:, -1] = 1.0
    out = np.empty((n_paths, n_days), dtype=np.int64)
    first_cum = np.cumsum(first_dist)
    first_cum[-1] = 1.0
    out[:, 0] = np.searchsorted(first_cum, rng.random(n_paths), side="right")
    for t in range(1, n_days):
        u = rng.random(n_paths)
        out[:, t] = (u[:, None] >= cum[out[:, t - 1]]).sum(axis=1)
    return out


def simulate(
    model: RegimeSwitchingGBM,
    n_days: int,
    n_paths: int,
    rng: np.random.Generator,
    steps_per_day: int = 1,
    s0: float = 1.0,
    regimes: IntArray | None = None,
) -> Simulation:
    """Simule S par la solution exacte et par Euler, avec les mêmes ΔW."""
    if regimes is None:
        regimes = simulate_chain(model.transmat, model.startprob, n_days, n_paths, rng)
    h = 1.0 / steps_per_day
    states = np.repeat(regimes, steps_per_day, axis=1)
    mu = model.mu[states]
    sig = model.sigma[states]
    dw = rng.standard_normal(states.shape) * np.sqrt(h)
    log_inc = (mu - 0.5 * sig**2) * h + sig * dw
    zeros = np.zeros((states.shape[0], 1))
    exact = s0 * np.exp(np.concatenate([zeros, np.cumsum(log_inc, axis=1)], axis=1))
    euler = s0 * np.concatenate([zeros + 1.0, np.cumprod(1.0 + mu * h + sig * dw, axis=1)], axis=1)
    return Simulation(regimes=regimes, exact=exact, euler=euler, log_increments=log_inc, step=h)


def quadratic_variation(sim: Simulation) -> pd.DataFrame:
    """Variation quadratique réalisée de ln S contre ∫σ²_{Z_t} dt, trajectoire par trajectoire."""
    realized = (sim.log_increments**2).sum(axis=1)
    return pd.DataFrame({"realisee": realized})


def integrated_variance(model: RegimeSwitchingGBM, regimes: IntArray) -> FloatArray:
    """∫_0^T σ²_{Z_t} dt (pas d'un jour) pour chaque trajectoire."""
    return np.asarray((model.sigma[regimes] ** 2).sum(axis=1), dtype=np.float64)


def _slope(h: FloatArray, err: FloatArray) -> float:
    ok = err > 0
    return float(np.polyfit(np.log(h[ok]), np.log(err[ok]), 1)[0])


def euler_convergence(
    model: RegimeSwitchingGBM,
    rng: np.random.Generator,
    n_days: int = 30,
    n_paths: int = 2000,
    steps_per_day: Sequence[int] = (1, 2, 4, 8, 16, 32),
) -> tuple[pd.DataFrame, float, float]:
    """Erreurs forte et faible d'Euler en T = n_days, pour plusieurs pas h.

    - erreur forte : E|S_T^Euler - S_T| (mêmes ΔW) ;
    - erreur faible : |E[S_T^Euler | Z] - E[S_T | Z]| = |Π(1 + μ h) - exp(Σ μ h)|,
      calculée exactement (sans bruit Monte-Carlo) puis moyennée sur les régimes.

    Renvoie le tableau et les ordres estimés (pentes log-log).
    """
    regimes = simulate_chain(model.transmat, model.startprob, n_days, n_paths, rng)
    rows = []
    for m in steps_per_day:
        sim = simulate(model, n_days, n_paths, rng, steps_per_day=m, regimes=regimes)
        strong = float(np.abs(sim.euler[:, -1] - sim.exact[:, -1]).mean())
        h = 1.0 / m
        mu_path = model.mu[regimes]
        weak_cond = np.abs(np.prod((1 + mu_path * h) ** m, axis=1) - np.exp(mu_path.sum(axis=1)))
        rows.append({"pas_h": h, "erreur_forte": strong, "erreur_faible": float(weak_cond.mean())})
    table = pd.DataFrame(rows).set_index("pas_h")
    h_arr = table.index.to_numpy(dtype=np.float64)
    strong_order = _slope(h_arr, table["erreur_forte"].to_numpy())
    weak_order = _slope(h_arr, table["erreur_faible"].to_numpy())
    return table, strong_order, weak_order


def monte_carlo_var_es(
    model: RegimeSwitchingGBM,
    first_dist: FloatArray,
    rng: np.random.Generator,
    horizons: Sequence[int] = (1, 10, 30),
    tail_probs: Sequence[float] = (0.05, 0.01),
    n_paths: int = 20_000,
) -> pd.DataFrame:
    """VaR et ES Monte-Carlo de la perte relative 1 - S_H/S_0 (en %).

    ``first_dist`` = loi du régime du premier jour simulé, typiquement
    P(Z_{T+1} | F_T) = α_T · A (prévision du HMM à la dernière date connue).
    """
    max_h = max(horizons)
    regimes = simulate_chain(model.transmat, np.asarray(first_dist), max_h, n_paths, rng)
    log_ret = model.log_drift[regimes] + model.sigma[regimes] * rng.standard_normal(regimes.shape)
    cum = np.cumsum(log_ret, axis=1)
    rows = []
    for h in horizons:
        loss = 100 * (1 - np.exp(cum[:, h - 1]))
        for p in tail_probs:
            var = float(np.quantile(loss, 1 - p))
            rows.append(
                {
                    "horizon_jours": h,
                    "niveau": 1 - p,
                    "VaR_pct": var,
                    "ES_pct": float(loss[loss >= var].mean()),
                }
            )
    return pd.DataFrame(rows).set_index(["horizon_jours", "niveau"])


def parameter_recovery(
    model: RegimeSwitchingGBM,
    rng: np.random.Generator,
    n_days: int = 3000,
    seeds: Sequence[int] = (0, 1, 2),
    **fit_kwargs: Any,
) -> pd.DataFrame:
    """Simule une trajectoire journalière puis ré-estime un HMM gaussien 1D dessus.

    Compare par état (triés par rendement moyen croissant) : moyenne et écart-type du
    log-rendement en %, et persistance a_ii.
    """
    sim = simulate(model, n_days, 1, rng)
    returns_pct = 100 * sim.log_increments.reshape(-1, 1)
    fit = fit_gaussian_hmm(returns_pct, model.n_states, seeds, **fit_kwargs)
    order = np.argsort(model.log_drift, kind="stable")
    est = fit.model
    return pd.DataFrame(
        {
            "moyenne_vraie": 100 * model.log_drift[order],
            "moyenne_estimee": est.means_[:, 0],
            "ecart_type_vrai": 100 * model.sigma[order],
            "ecart_type_estime": np.sqrt(est.covars_[:, 0, 0]),
            "persistance_vraie": np.diag(model.transmat)[order],
            "persistance_estimee": np.diag(est.transmat_),
        },
        index=pd.Index(range(model.n_states), name="etat"),
    )
