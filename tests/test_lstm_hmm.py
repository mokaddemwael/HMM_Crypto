"""LSTM-HMM : équivalence initiale avec le HMM, causalité, apprentissage, pipeline."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # option « deep » : tests ignorés sans PyTorch

from hmmlearn.hmm import GaussianHMM  # noqa: E402

from hmm_crypto.config import ProjectConfig  # noqa: E402
from hmm_crypto.deep.lstm_hmm import LSTMHMM, train_lstm_hmm  # noqa: E402
from hmm_crypto.hmm.gaussian_hmm import filter_states  # noqa: E402

from .conftest import make_ohlcv, write_raw_csv  # noqa: E402


def _switching_data(n: int = 1200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """2 régimes ; la probabilité de changer augmente quand l'entrée u de la veille est haute."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        p_change = 1 / (1 + np.exp(-(-3.0 + 3.0 * u[t - 1])))
        s[t] = 1 - s[t - 1] if rng.random() < p_change else s[t - 1]
    x = rng.normal(np.where(s == 0, -1.5, 1.5), 1.0)[:, None]
    return x, u[:, None]


@pytest.fixture(scope="module")
def fitted() -> tuple[GaussianHMM, np.ndarray, np.ndarray]:
    x, u = _switching_data()
    hmm = GaussianHMM(n_components=2, covariance_type="full", n_iter=200, random_state=0)
    hmm.fit(x)
    return hmm, x, u


def _model(hmm: GaussianHMM, n_inputs: int, **kw: object) -> LSTMHMM:
    return LSTMHMM(hmm.startprob_, hmm.transmat_, hmm.means_, hmm.covars_, n_inputs, **kw)


def test_initial_model_equals_hmm(fitted: tuple) -> None:
    hmm, x, u = fitted
    out = _model(hmm, 1, hidden=4).infer(x, u)
    assert out.log_scales.sum() == pytest.approx(hmm.score(x), rel=1e-6)
    np.testing.assert_allclose(out.filtered, filter_states(hmm, x).filtered, atol=1e-4)
    np.testing.assert_allclose(out.transmats.sum(axis=2), 1.0)
    np.testing.assert_allclose(out.log_scale, 0.0)


def test_lstm_hmm_is_causal(fitted: tuple) -> None:
    hmm, x, u = fitted
    model = _model(hmm, 1, hidden=4, dynamic_emissions=True)
    torch.manual_seed(1)
    with torch.no_grad():
        model.trans_head.weight.normal_(0, 0.5)
        model.scale_head.weight.normal_(0, 0.5)
    cut = 800
    x2, u2 = x.copy(), u.copy()
    x2[cut:] += 5.0
    u2[cut:] -= 3.0
    a, b = model.infer(x, u), model.infer(x2, u2)
    np.testing.assert_array_equal(a.filtered[:cut], b.filtered[:cut])
    np.testing.assert_array_equal(a.predicted[: cut + 1], b.predicted[: cut + 1])


def test_training_learns_input_dependent_transitions(fitted: tuple) -> None:
    hmm, x, u = fitted
    n_fit = 900
    model = _model(hmm, 1, hidden=4, dynamic_emissions=False, dropout=0.0)
    init_val = model.infer(x, u).log_scales[n_fit:].mean()
    res = train_lstm_hmm(
        model,
        x[:n_fit],
        u[:n_fit],
        x,
        u,
        slice(n_fit, len(x)),
        epochs=60,
        lr=2e-2,
        weight_decay=1e-4,
        patience=60,
        seed=0,
    )
    assert res.best_validation > init_val + 0.01  # le contexte améliore la validation
    assert len(res.history) >= 1
    # la probabilité de changer d'état prédite croît avec u (vrai effet : +3)
    out = res.model.infer(x, u)
    stay = np.einsum("tk,tkk->t", out.filtered[:-1], out.transmats[1:])
    corr = np.corrcoef(1 - stay, u[:-1, 0])[0, 1]
    assert corr > 0.3


def test_lstm_pipeline_small(config: ProjectConfig) -> None:
    from hmm_crypto.pipelines import lstm_hmm_regimes as lr

    hmm = dataclasses.replace(config.hmm, n_states_grid=(2,), restarts_seeds=(0,), n_iter=200)
    cfg = dataclasses.replace(config, hmm=hmm)
    write_raw_csv(cfg, "BTC-USD", make_ohlcv(start="2021-06-01", periods=1500, seed=4))
    settings = lr.TrainingSettings(epochs=2, patience=2)
    report = lr.run_lstm_hmm(
        cfg,
        "BTC-USD",
        settings,
        hidden_grid=(4,),
        dynamic_grid=(True,),
        lr_grid=(5e-3,),
        weight_decay_grid=(1e-3,),
        ensemble_seeds=(42, 1),
    )
    comp = report.tables["comparaison"]
    assert set(comp.index.get_level_values(0)) == {"hmm", "lstm_hmm", "lstm_hmm_ensemble"}
    assert {"grille", "backtest", "graines", "predictions_modele_final"} <= set(report.tables)
    assert report.summary["modele_final"] in {"lstm_hmm", "lstm_hmm_ensemble"}
    out = lr.write_outputs(cfg, report)
    assert (out / "summary.json").is_file()


def test_lstm_pipeline_main_missing(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hmm_crypto.pipelines import lstm_hmm_regimes as lr

    monkeypatch.setenv("HMM_CRYPTO_ROOT", str(project))
    assert lr.main(["--ticker", "BTC-USD"]) == 1
    with pytest.raises(SystemExit):
        lr.main(["--ticker", "DOGE-USD"])


def test_ensemble_view_is_a_proper_mixture() -> None:
    from hmm_crypto.pipelines.lstm_hmm_regimes import ModelView, ensemble_view

    def view(v: float) -> ModelView:
        arr = np.full((3, 2), v)
        return ModelView(
            "m",
            arr,
            arr,
            arr,
            arr,
            np.full(3, v),
            np.full(3, v),
            np.log(np.full(3, v)),
            np.log(np.full(3, v)),
        )

    ens = ensemble_view("e", [view(0.2), view(0.6)])
    np.testing.assert_allclose(ens.predicted, 0.4)
    # densité du mélange = moyenne des densités (et non des log-densités)
    np.testing.assert_allclose(np.exp(ens.log_scales), 0.4)
