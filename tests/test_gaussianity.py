"""Tests du module de vérification de normalité (hmm_crypto.gaussianity)."""

import numpy as np
import pandas as pd
from scipy import stats

from hmm_crypto.gaussianity import (
    check_normality,
    hmm_input_features,
    hmm_pseudo_residuals,
)
from hmm_crypto.hmm import GaussianHMM
from hmm_crypto.simulate import simulate_market


def test_gaussian_sample_is_not_rejected():
    x = np.random.default_rng(1).normal(size=2000)
    rep = check_normality(x, "gauss")
    assert not rep.gaussian_rejected
    assert abs(rep.skewness) < 0.2 and abs(rep.excess_kurtosis) < 0.4


def test_heavy_tailed_sample_is_rejected():
    # Student-t à 3 ddl : queues épaisses typiques des rendements de cryptos
    x = np.random.default_rng(2).standard_t(3, size=2000)
    rep = check_normality(x, "t3")
    assert rep.gaussian_rejected
    assert rep.n_tests_rejecting == 5
    assert rep.excess_kurtosis > 1.0
    assert rep.aic_gap_t_vs_norm > 0  # la Student-t décrit mieux que la normale


def test_pseudo_residuals_k1_equal_standardised_data_and_keep_extreme_tails():
    """Régression : un clip trop serré de F(x) tronquait les extrêmes à ~ +/-7 sigma.

    Avec K = 1 (une seule gaussienne), pseudo-résidu == (x - mu) / sigma, extrêmes compris.
    """
    m = GaussianHMM(1)
    m.set_params(startprob=[1.0], transmat=[[1.0]], means=[[0.0]], covars=[[[1.0]]])
    X = np.array([[0.3], [-13.0], [12.0], [-0.5], [25.0]])
    z = hmm_pseudo_residuals(m, X, feature_idx=0)
    np.testing.assert_allclose(z, X[:, 0], rtol=1e-6, atol=1e-6)


def test_pseudo_residuals_of_true_hmm_are_standard_normal():
    """Si les paramètres sont les vrais, les pseudo-résidus suivent N(0, 1)."""
    m = GaussianHMM(2)
    m.set_params(
        startprob=[0.5, 0.5],
        transmat=[[0.95, 0.05], [0.10, 0.90]],
        means=[[0.0], [0.0]],
        covars=[[[1.0]], [[9.0]]],
    )
    X, _ = m.sample(4000, random_state=5)
    z = hmm_pseudo_residuals(m, X)
    assert abs(z.mean()) < 0.1
    assert abs(z.std(ddof=1) - 1.0) < 0.1
    assert abs(stats.kurtosis(z)) < 0.5
    # alors que les rendements bruts (mélange de variances) ont, eux, des queues épaisses
    assert stats.kurtosis(X[:, 0]) > 1.0


def test_input_features_are_causal():
    """Modifier le futur ne doit pas changer les features passées (pas de look-ahead)."""
    df, _ = simulate_market(300, random_state=0)
    f1 = hmm_input_features(df)
    df2 = df.copy()
    cut = df.index[250]
    df2.loc[df2.index > cut, ["open", "high", "low", "close", "volume"]] *= 7.0
    f2 = hmm_input_features(df2)
    common = f1.index[f1.index <= cut]
    pd.testing.assert_frame_equal(f1.loc[common], f2.loc[common])
