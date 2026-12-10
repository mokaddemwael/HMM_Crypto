"""Estimation, sélection, ordre canonique et lecture des régimes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from hmm_crypto.hmm.gaussian_hmm import (
    NoConvergedModelError,
    canonical_order,
    fit_gaussian_hmm,
    predictive_log_score,
    regime_table,
    reorder_states,
    select_n_states,
)


def _two_regime_sample(n: int = 600, seed: int = 0) -> np.ndarray:
    true = GaussianHMM(n_components=2, covariance_type="full", random_state=seed)
    true.startprob_ = np.array([0.5, 0.5])
    true.transmat_ = np.array([[0.97, 0.03], [0.05, 0.95]])
    true.means_ = np.array([[1.0, -0.5], [-1.5, 1.0]])
    true.covars_ = np.stack([np.eye(2) * 0.3, np.eye(2) * 1.2])
    x, _ = true.sample(n, random_state=seed)
    return np.asarray(x)


def test_fit_recovers_two_regimes_in_canonical_order() -> None:
    x = _two_regime_sample()
    fit = fit_gaussian_hmm(x, 2, seeds=[0, 1, 2], n_iter=300, tol=1e-4)
    assert fit.n_converged_seeds >= 1
    assert fit.model.means_[0, 0] < fit.model.means_[1, 0]  # état 0 = rendement le plus bas
    np.testing.assert_allclose(fit.model.means_[:, 0], [-1.5, 1.0], atol=0.3)
    assert np.diag(fit.model.transmat_).min() > 0.85
    assert fit.bic > fit.aic  # pénalité plus forte pour n grand
    assert fit.log_likelihood == pytest.approx(fit.model.score(x))


def test_fit_rejects_non_converged_and_bad_input() -> None:
    x = _two_regime_sample(200)
    with pytest.raises(NoConvergedModelError):
        fit_gaussian_hmm(x, 3, seeds=[0], n_iter=2, tol=1e-12)
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fit_gaussian_hmm(bad, 2, seeds=[0])


@pytest.mark.parametrize("cov_type", ["full", "diag", "spherical", "tied"])
def test_reorder_preserves_likelihood(cov_type: str) -> None:
    x = _two_regime_sample(300)
    model = GaussianHMM(n_components=3, covariance_type=cov_type, n_iter=50, random_state=0)
    model.fit(x)
    before = model.score(x)
    means = model.means_.copy()
    reorder_states(model, [2, 0, 1])
    assert model.score(x) == pytest.approx(before, rel=1e-10)
    np.testing.assert_allclose(model.means_, means[[2, 0, 1]])
    canonical_order(model)
    assert np.all(np.diff(model.means_[:, 0]) >= 0)
    with pytest.raises(ValueError, match="permutation"):
        reorder_states(model, [0, 0, 1])


def test_predictive_log_score_is_conditional_likelihood() -> None:
    x = _two_regime_sample(400)
    fit = fit_gaussian_hmm(x[:300], 2, seeds=[0, 1])
    score = predictive_log_score(fit.model, x[:300], x[300:])
    expected = (fit.model.score(x) - fit.model.score(x[:300])) / 100
    assert score == pytest.approx(expected, rel=1e-8)


def test_select_n_states_table() -> None:
    x = _two_regime_sample(500)
    table, fits = select_n_states(x[:400], x[400:], grid=[1, 2], seeds=[0, 1], n_iter=200)
    assert set(fits) <= {1, 2}
    assert {"aic_fit", "bic_fit", "val_log_score_per_day"} <= set(table.columns)
    # deux régimes réels : 2 états meilleurs que 1 au BIC
    assert table.loc[2, "bic_fit"] < table.loc[1, "bic_fit"]


def test_select_marks_failed_fits() -> None:
    x = _two_regime_sample(200)
    table, fits = select_n_states(x[:150], x[150:], grid=[3], seeds=[0], n_iter=2, tol=1e-12)
    assert not fits
    assert not bool(table.loc[3, "converged"])


def test_regime_table_in_original_units() -> None:
    x = _two_regime_sample(500)
    y = pd.DataFrame(x * [2.0, 1.0] + [0.1, 5.0], columns=["Rendement", "Autre"])
    scaler = StandardScaler().fit(y)
    fit = fit_gaussian_hmm(scaler.transform(y), 2, seeds=[0, 1])
    table = regime_table(fit.model, scaler, ["Rendement", "Autre"])
    assert list(table.index) == [0, 1]
    assert table["Rendement"].is_monotonic_increasing
    assert table["poids_stationnaire"].sum() == pytest.approx(1.0)
    assert (table["duree_moyenne_jours"] > 1).all()
    np.testing.assert_allclose(table["Rendement"], [-3.0 + 0.1, 2.0 + 0.1], atol=0.6)
