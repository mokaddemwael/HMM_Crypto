"""Synthetic regime-switching crypto market.

Why simulate?  On real data the "true" regimes are unknown, so we cannot
measure whether the HMM recovers them. On simulated data the ground truth is
known: we can check parameter recovery, decoding accuracy and whether the
trading strategy captures the edge that is *by construction* present.

Two simulators
--------------
1. `RegimeSpec` / `simulate_market` — legacy 3-state bull/bear/panic.
   The state-conditional Gaussians *overlap* (σ_bull=2.5 %, σ_bear=3.5 %),
   so Viterbi recovery saturates around 55–65 % even with a correct model.
   That is a property of the DGP, not a bug in the HMM.

2. `HamiltonSpec` / `simulate_hamilton` — clean 2-state Hamilton (1989) style:
   Low-Vol Bull vs High-Vol Bear with *well-separated* volatilities.
   Under correct specification, Viterbi recovery after label matching exceeds
   85 %. Use this to demonstrate that the algorithms work when assumptions hold,
   then contrast with real crypto (where they do not).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class RegimeSpec:
    names: list[str] = field(default_factory=lambda: ["bull", "bear", "panic"])
    mu: np.ndarray = field(default_factory=lambda: np.array([0.003, -0.0025, -0.010]))
    sigma: np.ndarray = field(default_factory=lambda: np.array([0.025, 0.035, 0.070]))
    transmat: np.ndarray = field(default_factory=lambda: np.array([
        [0.985, 0.012, 0.003],
        [0.020, 0.970, 0.010],
        [0.050, 0.100, 0.850],
    ]))
    volume_level: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.2, 2.5]))


@dataclass
class HamiltonSpec:
    """2-state Hamilton (1989) DGP: Low-Vol Bull vs High-Vol Bear.

    Volatilities are deliberately well separated (1.2 % vs 5.0 % daily) so that
    a correctly specified 2-state Gaussian HMM recovers the hidden path with
    high accuracy. Sticky transitions (0.98 / 0.96) match financial persistence.
    """
    names: list[str] = field(default_factory=lambda: ["low_vol_bull", "high_vol_bear"])
    # Volatilities well separated (1.0 % vs 5.5 % daily) so a correctly specified
    # 2-state HMM recovers the path with >85 % accuracy after label matching.
    mu: np.ndarray = field(default_factory=lambda: np.array([0.0012, -0.0025]))
    sigma: np.ndarray = field(default_factory=lambda: np.array([0.010, 0.055]))
    transmat: np.ndarray = field(default_factory=lambda: np.array([
        [0.98, 0.02],
        [0.05, 0.95],
    ]))
    volume_level: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.8]))


def _simulate_from_spec(
    n_days: int,
    mu: np.ndarray,
    sigma: np.ndarray,
    transmat: np.ndarray,
    volume_level: np.ndarray,
    start_price: float,
    start_date: str,
    random_state: int | None,
) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(random_state)
    K = len(mu)

    states = np.empty(n_days, dtype=int)
    states[0] = 0
    for t in range(1, n_days):
        states[t] = rng.choice(K, p=transmat[states[t - 1]])

    r = rng.normal(mu[states], sigma[states])
    close = start_price * np.exp(np.cumsum(r))
    open_ = np.r_[start_price, close[:-1]]
    # Intraday range scales with regime volatility
    span = np.abs(rng.normal(0, sigma[states] * 0.6))
    high = np.maximum(open_, close) * np.exp(span)
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, sigma[states] * 0.6)))
    volume = 1e6 * volume_level[states] * rng.lognormal(0, 0.3, n_days)

    idx = pd.date_range(start_date, periods=n_days, freq="D", name="date")
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    return df, pd.Series(states, index=idx, name="true_regime")


def simulate_market(
    n_days: int = 2000,
    spec: RegimeSpec | None = None,
    start_price: float = 10_000.0,
    start_date: str = "2018-01-01",
    random_state: int | None = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (ohlcv, true_regimes) from the legacy 3-state bull/bear/panic DGP."""
    spec = spec or RegimeSpec()
    return _simulate_from_spec(
        n_days, spec.mu, spec.sigma, spec.transmat, spec.volume_level,
        start_price, start_date, random_state,
    )


def simulate_hamilton(
    n_days: int = 2500,
    spec: HamiltonSpec | None = None,
    start_price: float = 10_000.0,
    start_date: str = "2018-01-01",
    random_state: int | None = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Clean 2-state Hamilton simulation (well-separated vols → high Viterbi recovery)."""
    spec = spec or HamiltonSpec()
    return _simulate_from_spec(
        n_days, spec.mu, spec.sigma, spec.transmat, spec.volume_level,
        start_price, start_date, random_state,
    )


def regime_overlap_summary(spec: RegimeSpec | HamiltonSpec) -> pd.DataFrame:
    """Diagnostic: pairwise |μ_i-μ_j| / sqrt(σ_i²+σ_j²) — small ⇒ overlapping ⇒ hard to recover."""
    mu, sig = np.asarray(spec.mu), np.asarray(spec.sigma)
    names = list(spec.names)
    rows = []
    for i in range(len(mu)):
        for j in range(i + 1, len(mu)):
            sep = abs(mu[i] - mu[j]) / np.sqrt(sig[i] ** 2 + sig[j] ** 2)
            # also vol ratio (more relevant when means are both near 0)
            vol_ratio = max(sig[i], sig[j]) / min(sig[i], sig[j])
            rows.append({
                "pair": f"{names[i]} vs {names[j]}",
                "mean_separation": sep,
                "vol_ratio": vol_ratio,
                "hard_to_separate": sep < 0.5 and vol_ratio < 1.8,
            })
    return pd.DataFrame(rows)
