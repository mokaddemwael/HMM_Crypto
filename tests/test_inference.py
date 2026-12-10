"""Inférence HMM écrite à la main : équivalence avec hmmlearn et causalité du filtre."""

from __future__ import annotations

import numpy as np
import pytest
from hmmlearn.hmm import GaussianHMM

from hmm_crypto.hmm.gaussian_hmm import filter_states, model_log_params
from hmm_crypto.hmm.inference import (
    expected_durations,
    forward_backward,
    forward_filter,
    gaussian_log_emissions,
    predict_next_state,
    stationary_distribution,
    viterbi,
)


@pytest.fixture(scope="module")
def fitted() -> tuple[GaussianHMM, np.ndarray]:
    """HMM à 3 états connu, données simulées, puis ré-ajusté."""
    true = GaussianHMM(n_components=3, covariance_type="full", random_state=0)
    true.startprob_ = np.array([0.6, 0.3, 0.1])
    true.transmat_ = np.array([[0.95, 0.04, 0.01], [0.05, 0.9, 0.05], [0.02, 0.08, 0.9]])
    true.means_ = np.array([[-2.0, 0.0], [0.0, 1.0], [2.0, -1.0]])
    true.covars_ = np.stack([np.eye(2) * s for s in (0.5, 1.0, 0.3)])
    x, _ = true.sample(400, random_state=1)
    model = GaussianHMM(n_components=3, covariance_type="full", n_iter=200, random_state=0)
    model.fit(x)
    return model, x


def _log_inputs(model: GaussianHMM, x: np.ndarray) -> tuple[np.ndarray, ...]:
    log_pi, log_a = model_log_params(model)
    return log_pi, log_a, gaussian_log_emissions(x, model.means_, model.covars_)


def test_log_likelihood_matches_hmmlearn(fitted: tuple[GaussianHMM, np.ndarray]) -> None:
    model, x = fitted
    res = forward_filter(*_log_inputs(model, x))
    assert res.log_likelihood == pytest.approx(model.score(x), rel=1e-9)
    assert res.log_scales.sum() == pytest.approx(res.log_likelihood)


def test_smoothing_matches_predict_proba(fitted: tuple[GaussianHMM, np.ndarray]) -> None:
    model, x = fitted
    gamma = forward_backward(*_log_inputs(model, x))
    np.testing.assert_allclose(gamma, model.predict_proba(x), atol=1e-8)


def test_viterbi_matches_predict(fitted: tuple[GaussianHMM, np.ndarray]) -> None:
    model, x = fitted
    path, logprob = viterbi(*_log_inputs(model, x))
    np.testing.assert_array_equal(path, model.predict(x))
    assert logprob == pytest.approx(model.decode(x)[0], rel=1e-9)


def test_filtered_rows_are_probabilities(fitted: tuple[GaussianHMM, np.ndarray]) -> None:
    model, x = fitted
    res = filter_states(model, x)
    np.testing.assert_allclose(res.filtered.sum(axis=1), 1.0)
    np.testing.assert_allclose(res.predicted.sum(axis=1), 1.0)
    assert (res.filtered >= 0).all()


def test_last_filtered_equals_last_smoothed(fitted: tuple[GaussianHMM, np.ndarray]) -> None:
    """À la dernière date, filtrage et lissage coïncident (plus de futur)."""
    model, x = fitted
    np.testing.assert_allclose(
        filter_states(model, x).filtered[-1], model.predict_proba(x)[-1], atol=1e-8
    )


def test_filter_is_causal_but_smoothing_is_not() -> None:
    """Modifier le futur ne change pas le filtre passé, mais change le lissage.

    Régimes volontairement proches (moyennes 0 et 0,5) pour que l'information
    future pèse réellement sur le lissage.
    """
    log_pi = np.log([0.5, 0.5])
    log_a = np.log([[0.95, 0.05], [0.05, 0.95]])
    means = np.array([[0.0], [0.5]])
    covars = np.ones((2, 1, 1))
    rng = np.random.default_rng(0)
    x = rng.normal(0.25, 1.0, size=(300, 1))
    cut = 150
    x_future_changed = x.copy()
    x_future_changed[cut:] += 2.0  # futur fortement « haussier »

    log_b = gaussian_log_emissions(x, means, covars)
    log_b_changed = gaussian_log_emissions(x_future_changed, means, covars)

    f_a = forward_filter(log_pi, log_a, log_b).filtered[:cut]
    f_b = forward_filter(log_pi, log_a, log_b_changed).filtered[:cut]
    np.testing.assert_array_equal(f_a, f_b)

    s_a = forward_backward(log_pi, log_a, log_b)[:cut]
    s_b = forward_backward(log_pi, log_a, log_b_changed)[:cut]
    assert np.abs(s_a - s_b).max() > 0.05


def test_predicted_is_previous_filtered_times_a(fitted: tuple[GaussianHMM, np.ndarray]) -> None:
    model, x = fitted
    res = filter_states(model, x)
    np.testing.assert_allclose(res.predicted[1:], res.filtered[:-1] @ model.transmat_, atol=1e-10)
    np.testing.assert_allclose(res.predicted[0], model.startprob_)
    np.testing.assert_allclose(
        predict_next_state(res.filtered[-1], model.transmat_, 2),
        res.filtered[-1] @ model.transmat_ @ model.transmat_,
    )
    with pytest.raises(ValueError, match="horizon"):
        predict_next_state(res.filtered[-1], model.transmat_, 0)


def test_stationary_and_durations() -> None:
    a = np.array([[0.9, 0.1], [0.2, 0.8]])
    pi = stationary_distribution(a)
    np.testing.assert_allclose(pi, [2 / 3, 1 / 3])
    np.testing.assert_allclose(pi @ a, pi)
    np.testing.assert_allclose(expected_durations(a), [10.0, 5.0])
    assert np.isinf(expected_durations(np.eye(2))).all()


def test_input_validation() -> None:
    log_pi = np.log([0.5, 0.5])
    log_a = np.log(np.full((2, 2), 0.5))
    with pytest.raises(ValueError, match="vide"):
        forward_filter(log_pi, log_a, np.empty((0, 2)))
    with pytest.raises(ValueError, match="incohérentes"):
        forward_filter(log_pi, log_a, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="forme"):
        viterbi(log_pi, log_a, np.zeros(3))
    impossible = np.full((2, 2), -np.inf)
    with pytest.raises(FloatingPointError):
        forward_filter(log_pi, log_a, impossible)
