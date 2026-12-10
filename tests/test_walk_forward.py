"""Ré-entraînement glissant : causalité par bloc, QLIKE, pipeline."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hmm_crypto.config import ProjectConfig
from hmm_crypto.pipelines import walk_forward as wf

from .conftest import make_ohlcv, write_raw_csv


def test_qlike_minimised_by_true_variance() -> None:
    rng = np.random.default_rng(0)
    r = rng.normal(0, 2.0, 20000)
    zeros = np.zeros_like(r)
    true = wf.qlike(r, zeros, np.full_like(r, 4.0))
    assert true < wf.qlike(r, zeros, np.full_like(r, 9.0))
    assert true < wf.qlike(r, zeros, np.full_like(r, 1.0))


def test_walk_forward_blocks_use_only_past() -> None:
    idx = pd.date_range("2020-01-01", periods=100)
    y = pd.DataFrame({"Rendement": np.arange(100.0)}, index=idx)
    seen: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []

    def fn(y_train: pd.DataFrame, y_hist: pd.DataFrame, n: int) -> wf.BlockOutput:
        seen.append((y_train.index.max(), y_hist.index[-n], n))
        z = np.zeros(n)
        return wf.BlockOutput(z, z, z, z, np.zeros((n, 3)), np.zeros((n, 3)), z)

    res = wf.walk_forward("t", y, start=60, refit_every=15, window=30, block_fn=fn)
    assert len(res.index) == 40
    for train_end, block_start, _ in seen:
        assert train_end < block_start  # la fenêtre d'apprentissage précède le bloc
    assert [n for *_, n in seen] == [15, 15, 10]


def test_walk_forward_pipeline_hmm_only(
    config: ProjectConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    hmm = dataclasses.replace(config.hmm, n_states_grid=(2,), restarts_seeds=(0,), n_iter=200)
    cfg = dataclasses.replace(config, hmm=hmm)
    write_raw_csv(cfg, "BTC-USD", make_ohlcv(start="2021-06-01", periods=1500, seed=4))
    monkeypatch.setattr(wf, "REFIT_GRID", (180,))
    monkeypatch.setattr(wf, "WINDOW_GRID", (None,))
    result = wf.run(cfg, "BTC-USD", with_lstm=False)
    comp = result["tables"]["comparaison"]
    methods = set(comp.index.get_level_values("methode"))
    assert {"hmm_statique", "hmm_walk_forward", "fenetre_30j (equipe)"} <= methods
    assert np.isfinite(comp["QLIKE"]).all()
    out = wf.write_outputs(cfg, "BTC-USD", result)
    assert (out / "comparaison.csv").is_file()


def test_walk_forward_lstm_block(config: ProjectConfig) -> None:
    pytest.importorskip("torch")
    hmm = dataclasses.replace(config.hmm, restarts_seeds=(0,), n_iter=200)
    cfg = dataclasses.replace(config, hmm=hmm)
    from hmm_crypto.features import hmm_observations

    y = hmm_observations(make_ohlcv(periods=500, seed=3))
    extra = pd.DataFrame({"RSI": np.zeros(len(y)), "MACD_pct": np.zeros(len(y))}, index=y.index)
    block = wf.lstm_block(cfg, y.iloc[:400], y, extra, 70, 2, seeds=(0,))
    assert block.mean.shape == (70,)
    np.testing.assert_allclose(block.pred_macro.sum(axis=1), 1.0)


def test_walk_forward_main_missing(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HMM_CRYPTO_ROOT", str(project))
    assert wf.main(["--ticker", "BTC-USD", "--no-lstm"]) == 1
    with pytest.raises(SystemExit):
        wf.main(["--ticker", "DOGE-USD"])


def test_lstm_walk_forward_sequential(config: ProjectConfig) -> None:
    pytest.importorskip("torch")
    hmm = dataclasses.replace(config.hmm, restarts_seeds=(0,), n_iter=200)
    cfg = dataclasses.replace(config, hmm=hmm)
    from hmm_crypto.features import hmm_observations

    y = hmm_observations(make_ohlcv(periods=560, seed=3))
    extra = pd.DataFrame({"RSI": np.zeros(len(y)), "MACD_pct": np.zeros(len(y))}, index=y.index)
    res = wf.lstm_walk_forward(
        cfg, y, extra, start=400, refit_every=70, window=None, n_states=2, seeds=(0,), n_jobs=1
    )
    assert len(res.data["mean"]) == len(y) - 400
    assert np.isfinite(res.data["log_score"]).all()
