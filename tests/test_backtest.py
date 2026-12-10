"""Indicateurs, moteur de backtest, métriques et stratégies."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hmm_crypto.backtest import (
    CostModel,
    deflated_sharpe,
    performance,
    probabilistic_sharpe,
    run_backtest,
    simple_returns,
)
from hmm_crypto.backtest.metrics import expected_max_sharpe, max_drawdown
from hmm_crypto.backtest.strategies import (
    buy_and_hold,
    combine_and,
    hmm_expected_return,
    macd_trend,
    rsi_mean_reversion,
)
from hmm_crypto.indicators import macd, rsi

from .conftest import make_ohlcv

IDX = pd.date_range("2024-01-01", periods=5, freq="D")


# --- indicateurs -----------------------------------------------------------------


def test_rsi_bounds_and_extremes() -> None:
    close = make_ohlcv(periods=200)["Close"]
    values = rsi(close).dropna()
    assert values.between(0, 100).all()
    up = pd.Series(np.arange(1.0, 40.0))
    assert rsi(up).dropna().eq(100.0).all()
    assert rsi(up[::-1].reset_index(drop=True)).dropna().eq(0.0).all()
    assert rsi(pd.Series(np.ones(30))).dropna().eq(50.0).all()
    with pytest.raises(ValueError):
        rsi(close, window=1)


def test_rsi_matches_wilder_recursion() -> None:
    close = make_ohlcv(periods=60, seed=2)["Close"]
    n = 14
    delta = close.diff().to_numpy()[1:]
    gains, losses = np.clip(delta, 0, None), np.clip(-delta, 0, None)
    # EMA alpha=1/n initialisée sur la première valeur (convention pandas adjust=False)
    g, lo = gains[0], losses[0]
    for k in range(1, len(delta)):
        g = g + (gains[k] - g) / n
        lo = lo + (losses[k] - lo) / n
    assert rsi(close, n).iloc[-1] == pytest.approx(100 - 100 / (1 + g / lo))


def test_macd_definition_and_causality() -> None:
    close = make_ohlcv(periods=120, seed=1)["Close"]
    out = macd(close)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    np.testing.assert_allclose(out["MACD"].iloc[30:], (ema12 - ema26).iloc[30:])
    np.testing.assert_allclose(out["MACD_hist"], out["MACD"] - out["MACD_signal"])
    changed = close.copy()
    changed.iloc[80:] *= 2
    pd.testing.assert_frame_equal(macd(changed).iloc[:80], out.iloc[:80])
    pd.testing.assert_series_equal(rsi(changed).iloc[:80], rsi(close).iloc[:80])
    with pytest.raises(ValueError):
        macd(close, fast=26, slow=12)


# --- moteur ----------------------------------------------------------------------


def test_engine_costs_and_values() -> None:
    returns = pd.Series([0.10, -0.05, 0.02, 0.0, 0.01], index=IDX)
    pos = pd.Series([1.0, 1.0, 0.0, 0.0, 1.0], index=IDX)
    bt = run_backtest(pos, returns, CostModel(fees_bps=10, slippage_bps=5))
    c = 0.0015
    np.testing.assert_allclose(bt["rotation"], [1, 0, 1, 0, 1])
    np.testing.assert_allclose(bt["gain_net"], [0.10 - c, -0.05, -c, 0.0, 0.01 - c])
    assert bt["valeur"].iloc[-1] == pytest.approx(np.prod(1 + bt["gain_net"]))


def test_engine_buy_and_hold_without_costs_tracks_price() -> None:
    close = make_ohlcv(periods=50)["Close"]
    ret = simple_returns(close).iloc[1:]
    bt = run_backtest(buy_and_hold(ret.index), ret, CostModel(0, 0))
    assert bt["valeur"].iloc[-1] == pytest.approx(close.iloc[-1] / close.iloc[0])


def test_engine_rejects_bad_inputs() -> None:
    returns = pd.Series(0.01, index=IDX)
    with pytest.raises(ValueError, match="index"):
        run_backtest(pd.Series(1.0, index=IDX[:4]), returns, CostModel())
    with pytest.raises(ValueError, match="levier"):
        run_backtest(pd.Series(2.0, index=IDX), returns, CostModel())
    with pytest.raises(ValueError, match="non finis"):
        run_backtest(pd.Series(1.0, index=IDX), returns.where(returns.index != IDX[0]), CostModel())


# --- métriques -------------------------------------------------------------------


def test_max_drawdown() -> None:
    assert max_drawdown(pd.Series([1.0, 1.2, 0.9, 1.3, 1.04])) == pytest.approx(-0.25)


def test_performance_on_known_series() -> None:
    returns = pd.Series([0.01, -0.02, 0.03, 0.0, 0.01], index=IDX)
    bt = run_backtest(pd.Series(1.0, index=IDX), returns, CostModel(0, 0))
    perf = performance(bt, periods_per_year=365)
    assert perf["rendement_total"] == pytest.approx(np.prod(1 + returns) - 1)
    expected_sr = returns.mean() / returns.std(ddof=1) * np.sqrt(365)
    assert perf["sharpe"] == pytest.approx(expected_sr)
    assert perf["max_drawdown"] == pytest.approx(-0.02)
    assert perf["taux_gain"] == pytest.approx(3 / 5)
    assert perf["nb_transactions"] == 1
    with pytest.raises(ValueError):
        performance(bt.iloc[:1])


def test_flat_strategy_metrics() -> None:
    bt = run_backtest(pd.Series(0.0, index=IDX), pd.Series(0.01, index=IDX), CostModel())
    perf = performance(bt)
    assert perf["sharpe"] == 0.0
    assert perf["sortino"] == 0.0
    assert np.isnan(perf["taux_gain"])


def test_psr_and_dsr() -> None:
    rng = np.random.default_rng(0)
    good = pd.Series(rng.normal(0.002, 0.01, 1000))
    noise = pd.Series(rng.normal(0.0, 0.01, 1000))
    assert probabilistic_sharpe(good) > 0.95
    assert 0.05 < probabilistic_sharpe(noise) < 0.95
    assert np.isnan(probabilistic_sharpe(good.iloc[:2]))
    trials = list(rng.normal(0.0, 0.05, 50))
    assert expected_max_sharpe(trials) > 0
    assert expected_max_sharpe([0.1]) == 0.0
    # plus d'essais => plus exigeant
    assert deflated_sharpe(good, trials) < probabilistic_sharpe(good)


# --- stratégies ------------------------------------------------------------------


def test_hmm_strategy_uses_expected_return() -> None:
    pred = pd.DataFrame({"pred_0": [0.9, 0.2, 0.5], "pred_1": [0.1, 0.8, 0.5]}, index=IDX[:3])
    means = np.array([-1.0, 1.0])
    pos = hmm_expected_return(pred, means, threshold=0.0)
    assert pos.tolist() == [0.0, 1.0, 0.0]  # E = -0.8, 0.6, 0.0 (pas > 0)
    assert hmm_expected_return(pred, means, threshold=-0.1).tolist() == [0.0, 1.0, 1.0]
    with pytest.raises(ValueError):
        hmm_expected_return(pred, np.array([1.0]))


def test_indicator_strategies_use_yesterday() -> None:
    frame = pd.DataFrame({"MACD": [1.0, -1.0, 2.0], "MACD_signal": [0.0, 0.0, 0.0]}, index=IDX[:3])
    assert macd_trend(frame).tolist() == [0.0, 1.0, 0.0]
    values = pd.Series([50, 25, 50, 75, 50, 20], index=pd.date_range("2024-01-01", periods=6))
    assert rsi_mean_reversion(values).tolist() == [0, 0, 1, 1, 0, 0]
    both = combine_and(pd.Series([1.0, 1.0, 0.0]), pd.Series([1.0, 0.0, 0.0]))
    assert both.tolist() == [1.0, 0.0, 0.0]
