"""Nettoyage, variables d'observation (causalité) et découpage chronologique."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hmm_crypto.config import ProjectConfig, SplitConfig
from hmm_crypto.data import clean_ohlcv, validate_ohlcv
from hmm_crypto.features import (
    BASE_FEATURES,
    FEATURES_WITH_VOLATILITY,
    LOG_VOLATILITY,
    RETURN,
    hmm_observations,
    ohlc_variables,
)
from hmm_crypto.splits import chronological_split

from .conftest import make_ohlcv


def test_clean_drops_inadmissible_rows_and_sorts() -> None:
    frame = make_ohlcv(periods=10)
    frame.iloc[3, frame.columns.get_loc("Close")] = -1.0
    frame = frame.iloc[::-1]
    report = validate_ohlcv(frame, "BTC-USD")
    clean = clean_ohlcv(frame, report)
    assert len(clean) == 9
    assert clean.index.is_monotonic_increasing
    with pytest.raises(ValueError):
        clean_ohlcv(frame.iloc[:5], report)


def test_ohlc_variables_values() -> None:
    frame = make_ohlcv(periods=5)
    out = ohlc_variables(frame)
    expected = 100 * np.log(frame["Close"].iloc[1] / frame["Close"].iloc[0])
    assert out["R_Close_Close"].iloc[1] == pytest.approx(expected)
    assert (out["Amplitude_High_Low"] >= 0).all()
    assert out.shape[1] == 10


def test_observations_shapes() -> None:
    frame = make_ohlcv(periods=60)
    y3 = hmm_observations(frame, with_volatility=False)
    y4 = hmm_observations(frame, with_volatility=True, volatility_window=30)
    assert list(y3.columns) == list(BASE_FEATURES)
    assert list(y4.columns) == list(FEATURES_WITH_VOLATILITY)
    assert len(y3) == 59  # premier jour perdu (rendement)
    assert len(y4) == 60 - 30  # fenêtre de 30 rendements
    assert not y4.isna().any().any()
    assert y4.index.name == "Date"


def test_observations_are_causal() -> None:
    """Changer les prix après la date t ne change aucune variable jusqu'à t."""
    frame = make_ohlcv(periods=80, seed=3)
    cut = frame.index[50]
    altered = frame.copy()
    altered.loc[altered.index > cut, ["Open", "High", "Low", "Close"]] *= 1.5
    altered.loc[altered.index > cut, "Volume"] *= 3
    a = hmm_observations(frame).loc[:cut]
    b = hmm_observations(altered).loc[:cut]
    pd.testing.assert_frame_equal(a, b)
    # sanity : le futur, lui, a bien changé
    assert (
        not hmm_observations(frame)
        .loc[cut:]
        .iloc[1:]
        .equals(hmm_observations(altered).loc[cut:].iloc[1:])
    )


def test_observations_reject_unsorted() -> None:
    with pytest.raises(ValueError, match="triée"):
        hmm_observations(make_ohlcv(periods=40).iloc[::-1])


def test_volatility_matches_rolling_std() -> None:
    frame = make_ohlcv(periods=40)
    y = hmm_observations(frame, volatility_window=10)
    returns = 100 * np.log(frame["Close"] / frame["Close"].shift(1))
    expected = np.log1p(returns.iloc[1:11].std())
    assert y[LOG_VOLATILITY].iloc[0] == pytest.approx(expected)


def test_chronological_split_no_leakage(config: ProjectConfig) -> None:
    frame = make_ohlcv(start="2021-06-01", periods=1500, seed=1)
    y = hmm_observations(frame)
    split = chronological_split(y, config.splits)
    assert split.y_fit.index.max() <= pd.Timestamp(config.splits.fit_end)
    assert split.y_val.index.min() > pd.Timestamp(config.splits.fit_end)
    assert split.y_test.index.min() > pd.Timestamp(config.splits.validation_end)
    assert len(split.y_all) == len(y)
    # scaler ajusté sur l'apprentissage uniquement
    np.testing.assert_allclose(split.x_fit.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(split.scaler.mean_, split.y_fit.mean().to_numpy())
    assert split.x_all.shape == (len(y), 4)
    assert split.feature_names[0] == RETURN
    assert split.x_val.shape[0] + split.x_test.shape[0] + split.x_fit.shape[0] == len(y)


def test_split_errors(config: ProjectConfig) -> None:
    y = hmm_observations(make_ohlcv(start="2021-06-01", periods=200))
    with pytest.raises(ValueError, match="vide"):
        chronological_split(y, config.splits)
    with pytest.raises(ValueError, match="trié"):
        chronological_split(y.iloc[::-1], config.splits)
    assert isinstance(config.splits, SplitConfig)
