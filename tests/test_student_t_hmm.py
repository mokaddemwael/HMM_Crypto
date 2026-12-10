"""Tests for the Student-t HMM (EM with latent scale weights)."""

import numpy as np
import pytest

from hmm_crypto.hmm import GaussianHMM
from hmm_crypto.selection import Standardizer
from hmm_crypto.student_t_hmm import StudentTHMM, _log_student_t


def test_student_t_log_density_matches_scipy():
    from scipy.stats import multivariate_t
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    mean = np.array([0.1, -0.2])
    cov = np.array([[1.0, 0.3], [0.3, 0.8]])
    nu = 4.0
    ours = _log_student_t(X, mean, cov, nu)
    # scipy multivariate_t uses shape matrix = cov * (nu/(nu-2)) for the covariance
    # parameterisation: we use the *dispersion* matrix Σ in the density formula
    # matching Liu & Rubin / Peel & McLachlan (Σ in the Mahalanobis term).
    ref = multivariate_t.logpdf(X, loc=mean, shape=cov, df=nu)
    np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-5)


def test_em_loglik_nondecreasing():
    rng = np.random.default_rng(1)
    # mixture of two t-like clusters
    X = np.vstack([
        rng.standard_t(3, size=(200, 1)) * 0.5,
        rng.standard_t(3, size=(200, 1)) * 2.0 + 0.5,
    ])
    rng.shuffle(X)
    m = StudentTHMM(2, df=3.0, n_init=1, n_iter=30, random_state=0).fit(X)
    ll = m.history_.log_likelihoods
    diffs = np.diff(ll)
    assert np.all(diffs >= -1e-6), f"loglik decreased: {diffs.min()}"


def test_filter_proba_is_causal():
    """Changing the future must not change past filtered probabilities."""
    m = StudentTHMM(2, df=4.0, n_init=3, random_state=0)
    m.set_params(
        startprob=[0.5, 0.5],
        transmat=[[0.9, 0.1], [0.2, 0.8]],
        means=[[0.0], [0.0]],
        covars=[[[0.5]], [[4.0]]],
        dfs=[4.0, 4.0],
    )
    X, _ = m.sample(300, random_state=2)
    a1 = m.filter_proba(X)
    X2 = X.copy()
    X2[200:] *= 5.0
    a2 = m.filter_proba(X2)
    np.testing.assert_allclose(a1[:200], a2[:200], atol=1e-10)


def test_student_t_beats_gaussian_on_heavy_tails_ll():
    """On pure Student-t data, Student-t HMM should get higher log-likelihood than Gaussian."""
    true = StudentTHMM(2, df=3.0)
    true.set_params(
        startprob=[0.6, 0.4],
        transmat=[[0.95, 0.05], [0.10, 0.90]],
        means=[[0.0], [0.0]],
        covars=[[[0.5]], [[3.0]]],
        dfs=[3.0, 3.0],
    )
    X, _ = true.sample(1500, random_state=5)
    X = Standardizer().fit_transform(X)
    g = GaussianHMM(2, n_init=3, random_state=0).fit(X)
    t = StudentTHMM(2, df=3.0, n_init=3, random_state=0).fit(X)
    assert t.score(X) > g.score(X)


def test_recover_hamilton_like_states():
    from hmm_crypto.features import build_features
    from hmm_crypto.metrics import viterbi_recovery
    from hmm_crypto.simulate import simulate_hamilton

    df, truth = simulate_hamilton(1800, random_state=3)
    feats = build_features(df).dropna()
    truth = truth.loc[feats.index].to_numpy()
    X = Standardizer().fit_transform(feats[["log_ret", "log_vol_20"]].to_numpy())
    # DGP is Gaussian; Student-t with moderate ν should still recover well
    m = StudentTHMM(2, df=5.0, n_init=5, random_state=0).fit(X)
    rec = viterbi_recovery(m, X, truth)
    assert rec.accuracy >= 0.80
