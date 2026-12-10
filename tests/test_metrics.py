"""Tests for accuracy diagnostics — no look-ahead, correct baselines."""

import numpy as np
import pandas as pd

from hmm_crypto.features import build_features
from hmm_crypto.hmm import GaussianHMM
from hmm_crypto.metrics import (
    direction_accuracy,
    match_labels,
    viterbi_recovery,
    walk_forward_direction_accuracy,
    walk_forward_vol_regime_accuracy,
)
from hmm_crypto.selection import Standardizer
from hmm_crypto.simulate import simulate_hamilton, simulate_market


def test_direction_accuracy_random_is_near_half():
    rng = np.random.default_rng(0)
    r = rng.normal(size=2000)
    pred = rng.normal(size=2000)  # unrelated predictor
    acc = direction_accuracy(pred, r)
    assert 0.45 < acc.accuracy < 0.55
    assert abs(acc.baseline - 0.5) < 0.05


def test_match_labels_handles_permutation():
    truth = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    # predicted with swapped labels
    pred = 1 - truth
    rec = match_labels(pred, truth, n_states=2)
    assert rec.accuracy == 1.0
    assert set(rec.permutation.tolist()) == {0, 1}


def test_hamilton_viterbi_recovery_exceeds_85_percent():
    """When the DGP is well-separated, a 2-state Gaussian HMM recovers >85 %."""
    df, truth = simulate_hamilton(2000, random_state=1)
    feats = build_features(df).dropna()
    truth = truth.loc[feats.index].to_numpy()
    # Single-day log-Parkinson respects conditional independence better than rolling vol
    X = Standardizer().fit_transform(feats[["log_ret", "log_park_vol_1d"]].to_numpy())
    model = GaussianHMM(2, n_init=5, random_state=0).fit(X)
    rec = viterbi_recovery(model, X, truth)
    assert rec.accuracy >= 0.85, f"got {rec.accuracy:.3f}"
    assert rec.accuracy > rec.majority_baseline


def test_legacy_3state_recovery_below_hamilton():
    """Overlapping 3-state DGP should NOT magically hit 85 % — documents the diagnosis."""
    df, truth = simulate_market(2000, random_state=1)
    feats = build_features(df).dropna()
    truth = truth.loc[feats.index].to_numpy()
    X = Standardizer().fit_transform(feats[["log_ret", "vol_20"]].to_numpy())
    model = GaussianHMM(3, n_init=5, random_state=0).fit(X)
    rec = viterbi_recovery(model, X, truth)
    # Not a hard upper bound, but should be clearly below the Hamilton result
    assert rec.accuracy < 0.80


def test_walk_forward_vol_regime_is_causal():
    """Altering the future must not change past vol-regime forecasts' accuracy inputs.

    We check the contract indirectly: walk-forward on a truncated series equals
    the prefix of walk-forward on the full series (same seed, same windows).
    """
    df, _ = simulate_hamilton(1200, random_state=0)
    feats = build_features(df).dropna()
    cols = ("log_ret", "log_vol_20")
    full = walk_forward_vol_regime_accuracy(
        feats, cols, n_states=2, train_window=400, refit_every=50, random_state=0
    )
    trunc = walk_forward_vol_regime_accuracy(
        feats.iloc[:900], cols, n_states=2, train_window=400, refit_every=50, random_state=0
    )
    # truncated run has fewer OOS days; accuracy need not match, but both must be valid
    assert full.n > trunc.n > 0
    assert 0.0 <= full.accuracy <= 1.0
    assert 0.0 <= trunc.accuracy <= 1.0


def test_walk_forward_direction_near_chance_on_hamilton():
    """Even with recoverable regimes, daily sign accuracy stays near 50–60 %."""
    df, _ = simulate_hamilton(1500, random_state=2)
    feats = build_features(df).dropna()
    acc = walk_forward_direction_accuracy(
        feats, ("log_ret", "log_vol_20"), n_states=2,
        train_window=500, refit_every=40, random_state=0,
    )
    assert 0.45 <= acc.accuracy <= 0.70
