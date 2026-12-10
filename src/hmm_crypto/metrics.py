"""Accuracy diagnostics — three *different* notions of "prediction accuracy".

The ~50–57 % figures in Phase 3 mix three incompatible targets. This module
separates them so the report can be honest about what is (and is not) predictable.

(a) Next-day *return direction* accuracy
    Predict sign(r_{t+1}) from the filtered forecast. On real crypto this is
    naturally ~50 % (Cont, 2001: daily sign is almost unpredictable).

(b) Next-day *volatility regime* accuracy
    Predict Low-Vol vs High-Vol via P(s_{t+1} | x_{1:t}) = α_t · A, using only
    the filtered probability (no look-ahead). Ground truth for day t+1 is
    |r_{t+1}| > τ, where τ is estimated on the *training* window only.

(c) Simulated hidden-state recovery
    Ex-post Viterbi path vs known truth, after optimal label permutation
    (Hungarian / linear sum assignment). Meaningful only when the generative
    assumptions hold (well-separated regimes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .hmm import GaussianHMM
from .selection import Standardizer, regime_statistics


@dataclass
class DirectionAccuracy:
    accuracy: float
    n: int
    baseline: float  # majority-class baseline (always predict the most frequent sign)


@dataclass
class VolRegimeAccuracy:
    accuracy: float
    n: int
    baseline: float          # always predict the majority vol class
    threshold: float         # τ fitted on train |r|
    hit_high_vol: float      # recall of the high-vol class
    hit_low_vol: float


@dataclass
class StateRecovery:
    accuracy: float
    n: int
    majority_baseline: float
    confusion: np.ndarray    # rows = predicted (after matching), cols = truth
    permutation: np.ndarray  # mapping predicted_label -> truth_label


# --------------------------------------------------------------------------- #
# (a) Direction
# --------------------------------------------------------------------------- #
def direction_accuracy(
    predicted_sign: np.ndarray, realized_return: np.ndarray
) -> DirectionAccuracy:
    """Accuracy of sign(predicted) vs sign(realized). Zeros in realized are dropped."""
    r = np.asarray(realized_return, dtype=float)
    p = np.asarray(predicted_sign, dtype=float)
    mask = r != 0
    y = (r[mask] > 0).astype(int)
    yhat = (p[mask] > 0).astype(int)
    if len(y) == 0:
        return DirectionAccuracy(np.nan, 0, np.nan)
    acc = float((yhat == y).mean())
    baseline = float(max(y.mean(), 1 - y.mean()))
    return DirectionAccuracy(acc, int(len(y)), baseline)


def direction_from_expected_return(exp_ret_next: np.ndarray) -> np.ndarray:
    return np.sign(np.asarray(exp_ret_next, dtype=float))


# --------------------------------------------------------------------------- #
# (b) Volatility regime (causal forecast)
# --------------------------------------------------------------------------- #
def vol_threshold_from_train(train_returns: np.ndarray, quantile: float = 0.5) -> float:
    """τ = quantile of |r| on the training window only (no look-ahead into test)."""
    return float(np.quantile(np.abs(np.asarray(train_returns, dtype=float)), quantile))


def binary_vol_label(returns: np.ndarray, threshold: float) -> np.ndarray:
    """1 = high-vol day (|r| > τ), 0 = low-vol day."""
    return (np.abs(np.asarray(returns, dtype=float)) > threshold).astype(int)


def state_vol_ranks(model, X: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Volatility rank of each state (0 = calmest) from train posteriors / emissions."""
    stats = regime_statistics(model, X, returns)
    return stats["vol_daily"].to_numpy().argsort().argsort()  # rank 0..K-1


def predict_next_vol_binary(
    model, X: np.ndarray, returns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Causal next-day Low/High-Vol forecast from α_t · A.

    Returns
    -------
    yhat : (T-1,)  predicted high-vol for days 1..T-1 (i.e. forecast made at t for t+1)
    filt_next : (T-1, K)  P(s_{t+1} | x_{1:t})
    """
    alpha = model.filter_proba(X)                 # P(s_t | x_1:t), causal
    p_next = alpha @ model.transmat_              # P(s_{t+1} | x_1:t)
    ranks = state_vol_ranks(model, X, returns)
    # High-vol states = those with rank >= median rank (for K=2: the turbulent one)
    high = ranks >= (model.n_states / 2.0)
    # Probability that tomorrow is high-vol, then hard classification
    p_high = p_next[:, high].sum(axis=1)
    yhat = (p_high >= 0.5).astype(int)
    # Forecast at t targets day t+1 -> drop last day (no realized r_{T+1} yet)
    return yhat[:-1], p_next[:-1]


def vol_regime_accuracy(
    model, X: np.ndarray, returns: np.ndarray, train_slice: slice, test_slice: slice,
    quantile: float = 0.5,
) -> VolRegimeAccuracy:
    """Out-of-sample next-day Low/High-Vol accuracy (filtered probabilities only).

    The model must already be fitted on X[train_slice]. Threshold τ and state
    ranking use the training window only.
    """
    X_tr, r_tr = X[train_slice], returns[train_slice]
    tau = vol_threshold_from_train(r_tr, quantile)

    # Forward filter over train+test so alpha at the start of test conditions on history
    start = train_slice.start or 0
    stop = test_slice.stop if test_slice.stop is not None else len(X)
    X_block = X[start:stop]
    r_block = returns[start:stop]
    yhat_block, _ = predict_next_vol_binary(model, X_block, r_tr)  # ranks from train returns via model

    # Indices of forecasts that target a test day
    # yhat_block[i] forecasts day start+i+1 ; keep those with start+i+1 in test_slice
    test_start = test_slice.start if test_slice.start is not None else 0
    test_stop = stop
    idxs = []
    targets = []
    for i in range(len(yhat_block)):
        target = start + i + 1
        if test_start <= target < test_stop:
            idxs.append(i)
            targets.append(target)
    if not idxs:
        return VolRegimeAccuracy(np.nan, 0, np.nan, tau, np.nan, np.nan)

    yhat = yhat_block[idxs]
    y = binary_vol_label(returns[np.array(targets)], tau)
    acc = float((yhat == y).mean())
    baseline = float(max(y.mean(), 1 - y.mean()))
    hit_hi = float((yhat[y == 1] == 1).mean()) if (y == 1).any() else np.nan
    hit_lo = float((yhat[y == 0] == 0).mean()) if (y == 0).any() else np.nan
    return VolRegimeAccuracy(acc, int(len(y)), baseline, tau, hit_hi, hit_lo)


def walk_forward_scores(
    features: pd.DataFrame,
    feature_cols: tuple[str, ...],
    n_states: int = 2,
    train_window: int = 730,
    refit_every: int = 30,
    return_col: str = "log_ret",
    quantile: float = 0.5,
    model_factory=None,
    random_state: int = 0,
    n_init: int = 2,
) -> tuple[DirectionAccuracy, VolRegimeAccuracy]:
    """Single walk-forward pass → both (a) direction and (b) vol-regime accuracies.

    One HMM fit per refit window. Strictly causal: scaler + model on
    [t0 - train_window, t0); forecasts use filter_proba only.
    """
    cols = list(feature_cols)
    data = features[cols + ([return_col] if return_col not in cols else [])].dropna()
    X_all = data[cols].to_numpy()
    r_all = data[return_col].to_numpy()
    T = len(data)
    if T <= train_window:
        raise ValueError(f"Need more than train_window={train_window} rows, got {T}")

    if model_factory is None:
        def model_factory(seed):
            return GaussianHMM(n_states, n_init=n_init, random_state=seed)

    y_vol_true, y_vol_pred = [], []
    dir_preds, dir_reals = [], []
    tau_last = np.nan

    for t0 in range(train_window, T, refit_every):
        t_end = min(t0 + refit_every, T)
        start = t0 - train_window
        scaler = Standardizer().fit(X_all[start:t0])
        X_train = scaler.transform(X_all[start:t0])
        model = model_factory(random_state).fit(X_train)

        tau = vol_threshold_from_train(r_all[start:t0], quantile)
        tau_last = tau
        stats = regime_statistics(model, X_train, r_all[start:t0])
        mu = stats["mean_daily_ret"].to_numpy()
        ranks = stats["vol_daily"].to_numpy().argsort().argsort()
        high = ranks >= (n_states / 2.0)

        X_block = scaler.transform(X_all[start:t_end])
        filt = model.filter_proba(X_block)
        p_next = filt @ model.transmat_
        p_high = p_next[:, high].sum(axis=1)
        yhat_vol = (p_high >= 0.5).astype(int)
        exp_ret = p_next @ mu

        for t in range(t0, t_end):
            i = (t - 1) - start
            if i < 0 or i >= len(yhat_vol):
                continue
            y_vol_pred.append(int(yhat_vol[i]))
            y_vol_true.append(int(abs(r_all[t]) > tau))
            dir_preds.append(float(exp_ret[i]))
            dir_reals.append(float(r_all[t]))

    y_vol_true = np.asarray(y_vol_true)
    y_vol_pred = np.asarray(y_vol_pred)
    if len(y_vol_true) == 0:
        vol = VolRegimeAccuracy(np.nan, 0, np.nan, tau_last, np.nan, np.nan)
    else:
        acc = float((y_vol_pred == y_vol_true).mean())
        baseline = float(max(y_vol_true.mean(), 1 - y_vol_true.mean()))
        hit_hi = float((y_vol_pred[y_vol_true == 1] == 1).mean()) if (y_vol_true == 1).any() else np.nan
        hit_lo = float((y_vol_pred[y_vol_true == 0] == 0).mean()) if (y_vol_true == 0).any() else np.nan
        vol = VolRegimeAccuracy(acc, int(len(y_vol_true)), baseline, float(tau_last), hit_hi, hit_lo)

    return direction_accuracy(np.asarray(dir_preds), np.asarray(dir_reals)), vol


def walk_forward_vol_regime_accuracy(
    features: pd.DataFrame,
    feature_cols: tuple[str, ...],
    n_states: int = 2,
    train_window: int = 730,
    refit_every: int = 30,
    return_col: str = "log_ret",
    quantile: float = 0.5,
    model_factory=None,
    random_state: int = 0,
) -> VolRegimeAccuracy:
    """Walk-forward OOS Low/High-Vol accuracy (wrapper around walk_forward_scores)."""
    _, vol = walk_forward_scores(
        features, feature_cols, n_states=n_states, train_window=train_window,
        refit_every=refit_every, return_col=return_col, quantile=quantile,
        model_factory=model_factory, random_state=random_state,
    )
    return vol


def walk_forward_direction_accuracy(
    features: pd.DataFrame,
    feature_cols: tuple[str, ...],
    n_states: int = 2,
    train_window: int = 730,
    refit_every: int = 30,
    return_col: str = "log_ret",
    model_factory=None,
    random_state: int = 0,
) -> DirectionAccuracy:
    """Walk-forward OOS next-day return direction accuracy (wrapper)."""
    direc, _ = walk_forward_scores(
        features, feature_cols, n_states=n_states, train_window=train_window,
        refit_every=refit_every, return_col=return_col,
        model_factory=model_factory, random_state=random_state,
    )
    return direc


# --------------------------------------------------------------------------- #
# (c) Simulated state recovery (ex-post, with label matching)
# --------------------------------------------------------------------------- #
def match_labels(predicted: np.ndarray, truth: np.ndarray, n_states: int) -> StateRecovery:
    """Accuracy after optimal permutation of predicted labels (Hungarian algorithm)."""
    pred = np.asarray(predicted, dtype=int)
    true = np.asarray(truth, dtype=int)
    K = n_states
    C = np.zeros((K, K))
    for a, b in zip(pred, true):
        if 0 <= a < K and 0 <= b < K:
            C[a, b] += 1
    # maximise agreement = minimise cost = -C
    r, c = linear_sum_assignment(-C)
    perm = np.full(K, -1, dtype=int)
    for i, j in zip(r, c):
        perm[i] = j
    matched = perm[pred]
    acc = float((matched == true).mean())
    # majority baseline: always predict the most frequent true state
    counts = np.bincount(true, minlength=K)
    baseline = float(counts.max() / len(true))
    # confusion after matching: rows = matched pred, cols = truth
    conf = np.zeros((K, K), dtype=int)
    for a, b in zip(matched, true):
        conf[a, b] += 1
    return StateRecovery(acc, len(true), baseline, conf, perm)


def viterbi_recovery(model, X: np.ndarray, truth: np.ndarray) -> StateRecovery:
    """Ex-post Viterbi decoding accuracy vs known regimes (simulation only)."""
    path = model.predict(X)
    return match_labels(path, truth, model.n_states)
