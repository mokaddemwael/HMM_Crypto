"""Variables RSI/MACD, métriques de régime, macro-régimes et pipeline de prédiction."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hmm_crypto.backtest.strategies import macro_regime_avoid_panic, macro_regime_long
from hmm_crypto.config import ConfigError, ProjectConfig, load_config
from hmm_crypto.evaluation.macro_regimes import (
    BEAR,
    BULL,
    PANIC,
    macro_mapping,
    panic_threshold,
)
from hmm_crypto.evaluation.regime_metrics import (
    aggregate_probabilities,
    best_threshold,
    confusion_table,
    horizon_accuracy,
    next_regime_accuracy,
    transition_events,
    transition_metrics,
    transition_probability,
)
from hmm_crypto.features import LOG_VOLATILITY, RETURN, hmm_observations, macd_percent

from .conftest import make_ohlcv, write_raw_csv

# --- variables RSI / MACD ---------------------------------------------------------


def test_extra_features_are_causal_and_scale_free() -> None:
    frame = make_ohlcv(periods=200, seed=5)
    y = hmm_observations(frame, extra=("RSI", "MACD_pct"))
    assert list(y.columns)[-2:] == ["RSI", "MACD_pct"]
    assert y["RSI"].between(0, 100).all()
    # MACD en % : invariant à un changement d'échelle du prix
    scaled = frame.copy()
    scaled[["Open", "High", "Low", "Close"]] *= 1000
    np.testing.assert_allclose(
        macd_percent(scaled["Close"]).dropna(), macd_percent(frame["Close"]).dropna()
    )
    # causalité : modifier le futur ne change pas le passé
    cut = frame.index[120]
    altered = frame.copy()
    altered.loc[altered.index > cut, ["Open", "High", "Low", "Close"]] *= 1.7
    pd.testing.assert_frame_equal(
        y.loc[:cut], hmm_observations(altered, extra=("RSI", "MACD_pct")).loc[:cut]
    )
    with pytest.raises(ValueError, match="inconnue"):
        hmm_observations(frame, extra=("ATR",))


def test_config_extra_features(project: Path) -> None:
    import yaml

    path = project / "configs" / "default.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["features"]["extra"] = ["RSI", "MACD_pct"]
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_config(root=project).features.extra == ("RSI", "MACD_pct")
    for bad, msg in ((["ATR"], "inconnues"), (["RSI", "RSI"], "doublons"), ("RSI", "liste")):
        raw["features"]["extra"] = bad
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        with pytest.raises(ConfigError, match=msg):
            load_config(root=project)


# --- métriques ---------------------------------------------------------------------

A = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1], [0.0, 0.3, 0.7]])


def _one_hot(path: list[int], k: int = 3) -> np.ndarray:
    return np.eye(k)[path]


def test_next_regime_accuracy_against_persistence() -> None:
    truth = [0, 0, 1, 1, 2, 2, 0]
    filt = _one_hot(truth)
    perfect = filt.copy()
    mask = np.ones(len(truth), dtype=bool)
    res = next_regime_accuracy(filt, perfect, mask)
    assert res["accuracy_modele"] == 1.0
    assert res["n"] == len(truth) - 1  # le premier jour n'a pas de veille
    # persistance : se trompe exactement aux 3 changements sur 6 jours évalués
    assert res["accuracy_persistance"] == pytest.approx(3 / 6)
    with pytest.raises(ValueError):
        next_regime_accuracy(filt, perfect, mask[:3])


def test_aggregation_and_macro_accuracy() -> None:
    probs = np.array([[0.2, 0.3, 0.5], [0.6, 0.1, 0.3]])
    agg = aggregate_probabilities(probs, [0, 0, 1], 2)
    np.testing.assert_allclose(agg, [[0.5, 0.5], [0.7, 0.3]])


def test_transition_probability_formula() -> None:
    filt = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]])
    p = transition_probability(filt, A)
    assert np.isnan(p[0])
    assert p[1] == pytest.approx(1 - 0.9)
    assert p[2] == pytest.approx(1 - (0.5 * 0.7 + 0.5 * 0.7))
    # groupes {0,1} et {2} : rester dans le groupe depuis l'état 0 = 0.9 + 0.1 = 1
    p_group = transition_probability(filt, A, mapping=[0, 0, 1])
    assert p_group[1] == pytest.approx(0.0)
    assert p_group[2] == pytest.approx(1 - (0.5 * 0.9 + 0.5 * 0.7))
    events = transition_events(_one_hot([0, 0, 1, 2]), mapping=[0, 0, 1])
    assert events.tolist() == [False, False, False, True]


def test_transition_metrics_on_informative_score() -> None:
    rng = np.random.default_rng(0)
    # chaîne simulée avec A connue : le score P(changement) doit être informatif
    states = [0]
    for _ in range(3000):
        states.append(rng.choice(3, p=A[states[-1]]))
    filt = _one_hot(states)
    mask = np.ones(len(states), dtype=bool)
    res = transition_metrics(filt, A, mask, threshold=0.2)
    assert res["auc"] > 0.6
    assert res["brier_skill_score"] > 0
    assert 0 < res["taux_transitions"] < 1
    thr = best_threshold(transition_probability(filt, A), transition_events(filt))
    assert 0 < thr < 1


def test_horizon_accuracy_and_confusion() -> None:
    truth = [0] * 50 + [1] * 50 + [2] * 50
    filt = _one_hot(truth)
    mask = np.ones(len(truth), dtype=bool)
    table = horizon_accuracy(filt, A, (1, 5), mask)
    assert list(table.index) == [1, 5]
    assert (table["accuracy_persistance"] <= 1).all()
    grouped = horizon_accuracy(filt, A, (1,), mask, mapping=[0, 0, 1])
    assert grouped.loc[1, "accuracy_modele"] >= table.loc[1, "accuracy_modele"]
    with pytest.raises(ValueError):
        horizon_accuracy(filt, A, (0,), mask)
    conf = confusion_table(filt, filt, mask, names={0: "a", 1: "b", 2: "c"})
    assert conf.to_numpy().trace() == len(truth) - 1


# --- macro-régimes et stratégies ---------------------------------------------------


def test_macro_mapping_rule() -> None:
    y_fit = pd.DataFrame({RETURN: np.zeros(100), LOG_VOLATILITY: np.log1p(np.linspace(1, 9, 100))})
    thr = panic_threshold(y_fit)
    assert thr == pytest.approx(np.quantile(np.linspace(1, 9, 100), 0.75))
    regimes = pd.DataFrame({RETURN: [0.5, -0.3, 0.1], LOG_VOLATILITY: np.log1p([2.0, 2.0, 9.0])})
    assert macro_mapping(regimes, thr) == [BULL, BEAR, PANIC]
    # sans volatilité 30 j : écart-type du rendement
    no_vol = pd.DataFrame({RETURN: [0.1, -0.1], "volatilite_rendement": [1.0, 5.0]})
    assert macro_mapping(no_vol, 3.0) == [BULL, PANIC]
    assert panic_threshold(pd.DataFrame({RETURN: [1.0, -1.0, 1.0, -1.0]})) > 0


def test_macro_strategies() -> None:
    idx = pd.date_range("2024-01-01", periods=3)
    pred = pd.DataFrame([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]], index=idx)
    assert macro_regime_long(pred).tolist() == [1.0, 0.0, 0.0]
    assert macro_regime_avoid_panic(pred).tolist() == [1.0, 1.0, 0.0]


# --- pipeline ---------------------------------------------------------------------


def test_regime_prediction_pipeline(config: ProjectConfig) -> None:
    from hmm_crypto.pipelines import regime_prediction as rp

    hmm = dataclasses.replace(config.hmm, n_states_grid=(2, 3), restarts_seeds=(0, 1), n_iter=300)
    cfg = dataclasses.replace(config, hmm=hmm)
    write_raw_csv(cfg, "BTC-USD", make_ohlcv(start="2021-06-01", periods=1500, seed=4))
    selection, chosen = rp.select_model(cfg, "BTC-USD", extras=((), ("RSI",)))
    assert selection["retenu_bic"].sum() >= 1
    assert chosen.fit.n_states in (2, 3)
    report = rp.evaluate(cfg, "BTC-USD", chosen)
    for name in ("accuracy_regime", "transitions", "backtest_regimes", "log_score_rendement"):
        assert name in report.tables
    acc = report.tables["accuracy_regime"]
    assert acc["accuracy_modele"].between(0, 1).all()
    out = rp.write_outputs(cfg, report, selection)
    assert (out / "summary.json").is_file()
    assert (out / "selection.csv").is_file()


def test_regime_prediction_main(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hmm_crypto.pipelines import regime_prediction as rp

    monkeypatch.setenv("HMM_CRYPTO_ROOT", str(project))
    assert rp.main(["--ticker", "BTC-USD"]) == 1
    with pytest.raises(SystemExit):
        rp.main(["--ticker", "DOGE-USD"])


def test_dynamic_transition_probability_matches_static() -> None:
    from hmm_crypto.evaluation.regime_metrics import transition_probability

    a = np.array([[0.9, 0.1], [0.3, 0.7]])
    filt = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    static = transition_probability(filt, a)
    dynamic = transition_probability(filt, np.repeat(a[None], 3, axis=0))
    np.testing.assert_allclose(static[1:], dynamic[1:])
    # matrice A_t différente à t=2 : seule p[2] change
    a_t = np.repeat(a[None], 3, axis=0)
    a_t[2] = [[0.5, 0.5], [0.5, 0.5]]
    p = transition_probability(filt, a_t)
    assert p[1] == pytest.approx(static[1])
    assert p[2] == pytest.approx(0.5)
