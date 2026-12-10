"""Tests browniens, temps d'arrêt, GBM à régimes, Euler, VaR : résultats théoriques connus."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hmm_crypto.stochastic.brownian_tests import (
    ljung_box,
    normality,
    regime_normality,
    variance_ratio,
    variance_ratio_table,
)
from hmm_crypto.stochastic.martingale import optional_stopping, run_lengths, sojourn_table
from hmm_crypto.stochastic.regime_gbm import (
    RegimeSwitchingGBM,
    euler_convergence,
    integrated_variance,
    monte_carlo_var_es,
    parameter_recovery,
    quadratic_variation,
    simulate,
    simulate_chain,
)
from hmm_crypto.stochastic.risk import (
    christoffersen_independence,
    kupiec_pof,
    mixture_var_es,
    predictive_var,
    rolling_gaussian_var,
    rolling_historical_var,
    var_backtest,
)

A2 = np.array([[0.98, 0.02], [0.05, 0.95]])


@pytest.fixture
def gbm() -> RegimeSwitchingGBM:
    return RegimeSwitchingGBM.from_log_return_moments(
        mean_log_pct=[-0.5, 0.2], sd_log_pct=[6.0, 2.0], transmat=A2, startprob=np.array([0.5, 0.5])
    )


# --- chapitre 1 ------------------------------------------------------------------


def test_normality_and_ljung_box_on_gaussian_noise() -> None:
    x = np.random.default_rng(0).normal(size=3000)
    res = normality(x)
    assert res["p_value_jb"] > 0.01
    assert abs(res["kurtosis_excedentaire"]) < 0.3
    lb = ljung_box(pd.Series(x))
    assert (lb["p_value"] > 0.01).all()
    with pytest.raises(ValueError):
        normality(x[:5])


def test_normality_rejects_fat_tails_and_lb_detects_garch_like() -> None:
    rng = np.random.default_rng(1)
    vol = np.repeat(rng.choice([0.5, 3.0], size=300), 10)  # volatilité par blocs
    x = vol * rng.normal(size=vol.size)
    assert normality(x)["p_value_jb"] < 1e-6
    lb = ljung_box(pd.Series(x), lags=(10,))
    assert lb.loc[("rendements_carres", 10), "p_value"] < 1e-6


def test_variance_ratio_random_walk_vs_trending() -> None:
    rng = np.random.default_rng(2)
    iid = rng.normal(size=4000)
    vr = variance_ratio(iid, 10)
    assert vr["variance_ratio"] == pytest.approx(1.0, abs=0.12)
    assert vr["p_value_robuste"] > 0.01
    ar = np.zeros(4000)
    for t in range(1, 4000):
        ar[t] = 0.3 * ar[t - 1] + iid[t]
    assert variance_ratio(ar, 10)["variance_ratio"] > 1.4
    assert variance_ratio(ar, 10)["p_value_robuste"] < 1e-6
    assert list(variance_ratio_table(iid).index) == [2, 5, 10, 20]
    with pytest.raises(ValueError):
        variance_ratio(iid[:10], 10)


def test_regime_normality() -> None:
    rng = np.random.default_rng(3)
    path = np.repeat([0, 1], 1000)
    x = pd.Series(np.where(path == 0, rng.normal(0, 1, 2000), rng.normal(0, 5, 2000)))
    table = regime_normality(x, path)
    assert normality(x)["p_value_jb"] < 1e-6  # mélange : non gaussien
    assert (table["p_value_jb"] > 0.001).all()  # chaque régime : gaussien
    with pytest.raises(ValueError):
        regime_normality(x, path[:10])


# --- chapitre 3 ------------------------------------------------------------------


def test_run_lengths_excludes_censored() -> None:
    runs = run_lengths(np.array([0, 0, 1, 1, 1, 0, 2, 2]))
    assert runs.to_dict("list") == {"etat": [1, 0], "duree": [3, 1]}
    assert run_lengths(np.array([], dtype=np.int64)).empty


def test_sojourns_are_geometric(gbm: RegimeSwitchingGBM) -> None:
    path = simulate_chain(gbm.transmat, gbm.startprob, 60_000, 1, np.random.default_rng(4))[0]
    table = sojourn_table(path, gbm.transmat)
    np.testing.assert_allclose(table["duree_moyenne_observee"], [50, 20], rtol=0.15)
    np.testing.assert_allclose(table["p_duree_1_observee"], [0.02, 0.05], atol=0.02)


def test_optional_stopping_theorem() -> None:
    res = optional_stopping(np.random.default_rng(5), n_paths=40_000)
    assert abs(res["esperance_M_tau"] - 1.0) < 4 * res["erreur_type"]
    assert res["proba_take_profit"] > 0.1
    assert res["proba_stop_loss"] > 0.1


# --- chapitres 5 et 6 ------------------------------------------------------------


def test_model_validation(gbm: RegimeSwitchingGBM) -> None:
    np.testing.assert_allclose(gbm.log_drift, [-0.005, 0.002])  # correction d'Itô
    assert gbm.mu[0] == pytest.approx(-0.005 + 0.5 * 0.06**2)
    with pytest.raises(ValueError):
        RegimeSwitchingGBM(gbm.mu, -gbm.sigma, gbm.transmat, gbm.startprob)
    with pytest.raises(ValueError):
        RegimeSwitchingGBM(gbm.mu, gbm.sigma, gbm.transmat * 2, gbm.startprob)
    with pytest.raises(ValueError):
        RegimeSwitchingGBM(gbm.mu, gbm.sigma[:1], gbm.transmat, gbm.startprob)
    with pytest.raises(ValueError):
        RegimeSwitchingGBM(gbm.mu, gbm.sigma, gbm.transmat, gbm.startprob * 3)
    table = pd.DataFrame({"Rendement": [-0.5, 0.2], "volatilite_rendement": [6.0, 2.0]})
    same = RegimeSwitchingGBM.from_regime_table(table, A2, gbm.startprob)
    np.testing.assert_allclose(same.mu, gbm.mu)


def test_chain_stationary_frequencies(gbm: RegimeSwitchingGBM) -> None:
    z = simulate_chain(gbm.transmat, gbm.startprob, 2000, 50, np.random.default_rng(6))
    # loi stationnaire : (0.05, 0.02) / 0.07
    assert (z == 0).mean() == pytest.approx(5 / 7, abs=0.05)


def test_martingale_property_of_discounted_price(gbm: RegimeSwitchingGBM) -> None:
    """E[S_T | Z] = exp(Σ μ_Z) : S_t exp(-∫μ) est une martingale."""
    rng = np.random.default_rng(7)
    sim = simulate(gbm, 20, 40_000, rng)
    ratio = sim.exact[:, -1] / np.exp(gbm.mu[sim.regimes].sum(axis=1))
    assert ratio.mean() == pytest.approx(1.0, abs=0.01)


def test_quadratic_variation_converges(gbm: RegimeSwitchingGBM) -> None:
    rng = np.random.default_rng(8)
    regimes = simulate_chain(gbm.transmat, gbm.startprob, 100, 50, rng)
    theory = integrated_variance(gbm, regimes)
    errors = []
    for m in (1, 50):
        sim = simulate(gbm, 100, 50, rng, steps_per_day=m, regimes=regimes)
        realized = quadratic_variation(sim)["realisee"].to_numpy()
        errors.append(np.mean(np.abs(realized / theory - 1)))
    assert errors[1] < errors[0] / 4  # l'erreur décroît comme 1/sqrt(nb de pas)
    assert errors[1] < 0.03


def test_euler_orders(gbm: RegimeSwitchingGBM) -> None:
    table, strong, weak = euler_convergence(gbm, np.random.default_rng(9), n_days=20, n_paths=3000)
    assert table["erreur_forte"].is_monotonic_decreasing  # h décroissant => erreur décroissante
    assert 0.35 < strong < 0.7  # ordre fort 1/2
    assert 0.85 < weak < 1.15  # ordre faible 1


def test_parameter_recovery(gbm: RegimeSwitchingGBM) -> None:
    table = parameter_recovery(gbm, np.random.default_rng(10), n_days=4000, n_iter=300)
    np.testing.assert_allclose(table["ecart_type_estime"], table["ecart_type_vrai"], rtol=0.15)
    np.testing.assert_allclose(table["persistance_estimee"], table["persistance_vraie"], atol=0.03)


def test_monte_carlo_var_matches_gaussian_single_regime() -> None:
    single = RegimeSwitchingGBM.from_log_return_moments([0.0], [2.0], np.eye(1), np.ones(1))
    table = monte_carlo_var_es(
        single, np.ones(1), np.random.default_rng(11), horizons=(1, 4), n_paths=200_000
    )
    # perte = 1 - exp(N(-σ²/2 h, σ² h)) ; VaR 99 % à 1 jour ≈ 1 - exp(-2.326 * 2 % - ...)
    expected = 100 * (1 - np.exp(-0.5 * 0.02**2 - 2.3263 * 0.02))
    assert table.loc[(1, 0.99), "VaR_pct"] == pytest.approx(expected, rel=0.02)
    assert table.loc[(4, 0.99), "VaR_pct"] > table.loc[(1, 0.99), "VaR_pct"]
    assert (table["ES_pct"] >= table["VaR_pct"]).all()


# --- VaR prédictive et backtesting -----------------------------------------------


def test_mixture_var_es_reduces_to_gaussian() -> None:
    var, es = mixture_var_es(np.array([1.0]), np.array([0.0]), np.array([1.0]), 0.05)
    assert var == pytest.approx(1.6449, abs=1e-3)
    assert es == pytest.approx(2.0627, abs=1e-3)
    var2, _ = mixture_var_es(np.array([0.5, 0.5]), np.array([0.0, 0.0]), np.array([1.0, 1.0]), 0.05)
    assert var2 == pytest.approx(var)
    with pytest.raises(ValueError):
        mixture_var_es(np.array([1.0]), np.array([0.0]), np.array([1.0]), 1.5)


def test_predictive_var_and_rolling_benchmarks() -> None:
    idx = pd.date_range("2024-01-01", periods=3)
    pred = pd.DataFrame([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], index=idx)
    out = predictive_var(pred, np.array([0.0, 0.0]), np.array([1.0, 3.0]), 0.05)
    assert out["VaR"].iloc[1] == pytest.approx(3 * out["VaR"].iloc[0])
    assert out["VaR"].iloc[0] < out["VaR"].iloc[2] < out["VaR"].iloc[1]

    r = pd.Series(np.random.default_rng(12).normal(0, 1, 500))
    g = rolling_gaussian_var(r, 250, 0.05)
    h = rolling_historical_var(r, 250, 0.05)
    assert g.iloc[:250].isna().all() and g.iloc[250:].notna().all()
    assert g.iloc[-1] == pytest.approx(1.645, abs=0.25)
    assert h.iloc[-1] == pytest.approx(1.645, abs=0.3)
    # causalité : la VaR de t ne dépend pas de r_t
    r2 = r.copy()
    r2.iloc[-1] = 100.0
    assert rolling_gaussian_var(r2, 250, 0.05).iloc[-1] == g.iloc[-1]


def test_kupiec_and_christoffersen() -> None:
    rng = np.random.default_rng(13)
    good = rng.random(2000) < 0.05
    assert kupiec_pof(good, 0.05)["p_value_kupiec"] > 0.01
    bad = rng.random(2000) < 0.15
    assert kupiec_pof(bad, 0.05)["p_value_kupiec"] < 1e-6
    none = np.zeros(100, dtype=bool)
    assert kupiec_pof(none, 0.05)["depassements"] == 0
    with pytest.raises(ValueError):
        kupiec_pof(np.array([], dtype=bool), 0.05)
    assert christoffersen_independence(good)["p_value_christoffersen"] > 0.01
    clustered = np.repeat(rng.random(200) < 0.05, 10)
    assert christoffersen_independence(clustered)["p_value_christoffersen"] < 1e-6
    assert christoffersen_independence(none)["lr_christoffersen"] == 0.0


def test_var_backtest_on_correct_model() -> None:
    rng = np.random.default_rng(14)
    r = pd.Series(rng.normal(0, 2, 3000))
    var = pd.Series(2 * 1.6449, index=r.index)
    res = var_backtest(r, var, 0.05)
    assert res["taux"] == pytest.approx(0.05, abs=0.012)
    assert res["p_value_kupiec"] > 0.01
