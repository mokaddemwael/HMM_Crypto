"""Pipeline complet sur un mini-projet synthétique (aucun accès réseau)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hmm_crypto.config import ProjectConfig
from hmm_crypto.pipelines import train_hmm

from .conftest import make_ohlcv, write_raw_csv


@pytest.fixture
def small_config(config: ProjectConfig) -> ProjectConfig:
    """Configuration réelle, mais HMM réduit pour que le test reste rapide."""
    hmm = dataclasses.replace(
        config.hmm,
        selected_states={"BTC-USD": 2},
        n_states_grid=(2, 3),
        restarts_seeds=(0, 1),
        n_iter=300,
    )
    cfg = dataclasses.replace(config, hmm=hmm)
    write_raw_csv(cfg, "BTC-USD", make_ohlcv(start="2021-06-01", periods=1500, seed=4))
    return cfg


def test_run_asset_outputs_are_consistent(small_config: ProjectConfig) -> None:
    res = train_hmm.run_asset(small_config, "BTC-USD", select=True)
    probs = res.probabilities
    assert res.fit.n_states == 2
    assert len(probs) == len(res.split.y_all)
    assert set(probs["periode"]) == {"fit", "validation", "test"}
    np.testing.assert_allclose(probs[["filt_0", "filt_1"]].sum(axis=1), 1.0)
    np.testing.assert_allclose(probs[["pred_0", "pred_1"]].sum(axis=1), 1.0)
    # pred_t = filt_{t-1} . A : la position du jour t ne dépend que de la veille
    a = res.fit.model.transmat_
    np.testing.assert_allclose(
        probs[["pred_0", "pred_1"]].to_numpy()[1:],
        probs[["filt_0", "filt_1"]].to_numpy()[:-1] @ a,
        atol=1e-10,
    )
    assert sum(res.next_day) == pytest.approx(1.0)
    assert res.selection is not None
    assert {2, 3} >= set(res.selection.index)
    assert set(res.log_scores) == {"fit", "validation", "test"}


def test_causality_end_to_end(small_config: ProjectConfig) -> None:
    """Altérer les prix de test ne change pas les probabilités filtrées antérieures."""
    base = train_hmm.run_asset(small_config, "BTC-USD").probabilities
    frame = make_ohlcv(start="2021-06-01", periods=1500, seed=4)
    cut = pd.Timestamp("2025-02-01")
    frame.loc[frame.index > cut, ["Open", "High", "Low", "Close"]] *= 0.5
    write_raw_csv(small_config, "BTC-USD", frame)
    altered = train_hmm.run_asset(small_config, "BTC-USD").probabilities
    cols = ["filt_0", "filt_1", "pred_0", "pred_1"]
    pd.testing.assert_frame_equal(base.loc[:cut, cols], altered.loc[:cut, cols])


def test_write_outputs_json_and_gitignore(small_config: ProjectConfig) -> None:
    res = train_hmm.run_asset(small_config, "BTC-USD")
    out = train_hmm.write_outputs(small_config, res)
    assert (out / "probabilities.csv").is_file()
    assert (out / "regimes.csv").is_file()
    params = json.loads((out / "params.json").read_text(encoding="utf-8"))
    assert params["n_states"] == 2
    assert np.allclose(np.sum(params["transmat"], axis=1), 1.0)
    assert (small_config.root / "outputs" / ".gitignore").read_text() == "*\n!.gitignore\n"
    assert not list(out.glob("*.pkl"))


def test_main_missing_data_and_unknown_ticker(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HMM_CRYPTO_ROOT", str(project))
    assert train_hmm.main(["--ticker", "BTC-USD"]) == 1  # CSV absent : avertissement, code 1
    with pytest.raises(SystemExit):
        train_hmm.main(["--ticker", "DOGE-USD"])


def test_backtest_pipeline_end_to_end(small_config: ProjectConfig) -> None:
    from hmm_crypto.pipelines import backtest_hmm

    report = backtest_hmm.run_backtest_asset(small_config, "BTC-USD")
    assert report.chosen_threshold in small_config.backtest.hmm_thresholds
    # le seuil est choisi sur la validation : sélection = Sharpe de validation
    assert report.chosen_threshold == report.threshold_selection["sharpe"].idxmax()
    strategies = {"buy_and_hold", "hmm", "macd", "rsi", "hmm_et_macd"}
    assert set(report.metrics.index.get_level_values(0)) == strategies
    assert set(report.metrics.index.get_level_values(1)) == {"validation", "test"}
    bh = report.metrics.loc[("buy_and_hold", "test")]
    assert bh["exposition_moyenne"] == 1.0
    assert bh["nb_transactions"] == 1
    assert 0.0 <= report.deflated_sharpe_test <= 1.0
    out = backtest_hmm.write_outputs(small_config, report)
    assert {p.name for p in out.iterdir()} == {
        "metrics.csv",
        "daily.csv",
        "threshold_selection.csv",
        "summary.json",
    }


def test_backtest_hmm_position_uses_only_past(small_config: ProjectConfig) -> None:
    """Altérer les prix après une date ne change aucune position antérieure ni ce jour-là."""
    from hmm_crypto.pipelines import backtest_hmm

    base = backtest_hmm.run_backtest_asset(small_config, "BTC-USD").daily
    frame = make_ohlcv(start="2021-06-01", periods=1500, seed=4)
    cut = pd.Timestamp("2025-02-01")
    frame.loc[frame.index > cut, ["Open", "High", "Low", "Close"]] *= 0.5
    write_raw_csv(small_config, "BTC-USD", frame)
    altered = backtest_hmm.run_backtest_asset(small_config, "BTC-USD").daily
    pos_cols = [c for c in base.columns if c.startswith("position_")]
    # position du jour cut+1 décidée à la clôture de cut : identique elle aussi
    end = cut + pd.Timedelta(days=1)
    pd.testing.assert_frame_equal(base.loc[:end, pos_cols], altered.loc[:end, pos_cols])


def test_backtest_main_missing_data(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hmm_crypto.pipelines import backtest_hmm

    monkeypatch.setenv("HMM_CRYPTO_ROOT", str(project))
    assert backtest_hmm.main(["--ticker", "BTC-USD"]) == 1
    with pytest.raises(SystemExit):
        backtest_hmm.main(["--ticker", "DOGE-USD"])


def test_stochastic_pipeline_end_to_end(small_config: ProjectConfig) -> None:
    from hmm_crypto.pipelines import stochastic_analysis as sa

    report = sa.run_stochastic_asset(small_config, "BTC-USD", n_paths=2000)
    expected = {
        "ch1_normalite",
        "ch1_ljung_box",
        "ch1_ratio_variance",
        "ch1_normalite_par_regime",
        "ch3_sejours",
        "ch5_parametres_gbm",
        "ch5_variation_quadratique",
        "ch6_convergence_euler",
        "ch6_var_es_monte_carlo",
        "risque_backtest_var",
        "regimes",
    }
    # la récupération n'existe que si un HMM 1D à 3 ou 2 états converge
    if report.summary["ch6_recuperation_nb_etats"] is not None:
        expected.add("ch6_recuperation_parametres")
    assert set(report.tables) == expected
    qv = report.tables["ch5_variation_quadratique"]
    assert qv.loc[24, "erreur_relative_moyenne"] < qv.loc[1, "erreur_relative_moyenne"]
    var = report.tables["risque_backtest_var"]
    assert set(var.index.get_level_values("methode")) == {
        "hmm",
        "gaussienne_365j",
        "historique_365j",
    }
    assert 0.3 < report.summary["ch6_ordre_fort_estime"] < 0.8
    out = sa.write_outputs(small_config, report)
    assert (out / "summary.json").is_file()
    assert len(list(out.glob("*.csv"))) == len(expected)


def test_stochastic_main(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hmm_crypto.pipelines import stochastic_analysis as sa

    monkeypatch.setenv("HMM_CRYPTO_ROOT", str(project))
    assert sa.main(["--ticker", "BTC-USD"]) == 1
    with pytest.raises(SystemExit):
        sa.main(["--ticker", "DOGE-USD"])
    with pytest.raises(SystemExit):
        sa.main(["--n-paths", "5"])
