"""Analyse stochastique d'un actif : chapitres 1, 3, 5 et 6 du cours.

1. **Ch. 1** - les log-rendements sont-ils des accroissements browniens ? (normalité,
   Ljung-Box, ratio de variance), globalement et dans chaque régime.
2. **Ch. 3** - durées de séjour (temps d'arrêt) contre la loi géométrique de la
   chaîne ; théorème d'arrêt illustré par simulation.
3. **Ch. 5** - GBM à changement de régime calibré sur le HMM (correction d'Itô),
   variation quadratique réalisée contre ∫σ² dt.
4. **Ch. 6** - convergence d'Euler (ordres fort et faible), ré-estimation des
   paramètres sur données simulées, VaR/ES Monte-Carlo à 1, 10 et 30 jours.
5. **Risque** - VaR prédictive HMM à 1 jour, comparée à la VaR gaussienne et
   historique glissantes, validée par les tests de Kupiec et Christoffersen sur la
   validation et le test.

Sorties : ``outputs/stochastic/<ticker>/`` (CSV + ``summary.json``), ignoré par Git.

Usage : ``python -m hmm_crypto.pipelines.stochastic_analysis [--ticker BTC-USD]``
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hmm_crypto.config import ProjectConfig, load_config
from hmm_crypto.features import RETURN
from hmm_crypto.hmm.gaussian_hmm import NoConvergedModelError, fit_gaussian_hmm, regime_table
from hmm_crypto.logging_utils import get_logger
from hmm_crypto.paths import resolve_in_project
from hmm_crypto.pipelines.train_hmm import AssetResult, run_asset
from hmm_crypto.stochastic.brownian_tests import (
    ljung_box,
    normality,
    regime_normality,
    variance_ratio_table,
)
from hmm_crypto.stochastic.martingale import optional_stopping, sojourn_table
from hmm_crypto.stochastic.regime_gbm import (
    RegimeSwitchingGBM,
    euler_convergence,
    integrated_variance,
    monte_carlo_var_es,
    parameter_recovery,
    quadratic_variation,
    simulate,
)
from hmm_crypto.stochastic.risk import (
    predictive_var,
    rolling_gaussian_var,
    rolling_historical_var,
    var_backtest,
)

LOGGER = get_logger(__name__)
OUTPUT_DIR = "outputs/stochastic"
TAIL_PROBS = (0.05, 0.01)
ROLLING_WINDOW = 365
RECOVERY_STATES = (3, 2)  # 3 états, ou 2 si 3 ne converge pas


@dataclass
class StochasticReport:
    ticker: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


def _brownian_section(hmm: AssetResult, report: StochasticReport) -> None:
    r = hmm.split.y_all[RETURN]
    periods = hmm.probabilities["periode"]
    rows = [{"periode": "tout", **normality(r)}]
    for p in ("fit", "validation", "test"):
        rows.append({"periode": p, **normality(r[periods == p])})
    report.tables["ch1_normalite"] = pd.DataFrame(rows).set_index("periode")
    report.tables["ch1_ljung_box"] = ljung_box(r)
    vr = pd.concat(
        {
            "fit": variance_ratio_table(r[periods == "fit"]),
            "tout": variance_ratio_table(r),
        },
        names=["periode"],
    )
    report.tables["ch1_ratio_variance"] = vr
    path = hmm.probabilities["viterbi"].to_numpy()
    report.tables["ch1_normalite_par_regime"] = regime_normality(r, path)


def _stopping_section(hmm: AssetResult, report: StochasticReport, rng: np.random.Generator) -> None:
    path = hmm.probabilities["viterbi"].to_numpy()
    report.tables["ch3_sejours"] = sojourn_table(path, hmm.fit.model.transmat_)
    report.summary["ch3_theoreme_arret"] = optional_stopping(rng)


def _simulation_section(
    config: ProjectConfig,
    hmm: AssetResult,
    report: StochasticReport,
    rng: np.random.Generator,
    n_paths: int,
) -> None:
    model = hmm.fit.model
    gbm = RegimeSwitchingGBM.from_regime_table(hmm.regimes, model.transmat_, model.startprob_)
    report.tables["ch5_parametres_gbm"] = pd.DataFrame(
        {
            "mu_journalier": gbm.mu,
            "sigma_journalier": gbm.sigma,
            "derive_log_mu_moins_demi_sigma2": gbm.log_drift,
            "mu_annualise": gbm.mu * config.backtest.periods_per_year,
            "sigma_annualise": gbm.sigma * np.sqrt(config.backtest.periods_per_year),
        },
        index=pd.Index(range(gbm.n_states), name="etat"),
    )

    qv_rows = []
    sim_days = 365
    base = simulate(gbm, sim_days, 200, rng)
    theory = integrated_variance(gbm, base.regimes)
    for m in (1, 24):
        sim = simulate(gbm, sim_days, 200, rng, steps_per_day=m, regimes=base.regimes)
        realized = quadratic_variation(sim)["realisee"].to_numpy()
        qv_rows.append(
            {
                "pas_par_jour": m,
                "vq_realisee_moyenne": float(realized.mean()),
                "integrale_sigma2_moyenne": float(theory.mean()),
                "erreur_relative_moyenne": float(np.mean(np.abs(realized / theory - 1))),
            }
        )
    report.tables["ch5_variation_quadratique"] = pd.DataFrame(qv_rows).set_index("pas_par_jour")

    conv, strong, weak = euler_convergence(gbm, rng, n_days=30, n_paths=2000)
    report.tables["ch6_convergence_euler"] = conv
    report.summary["ch6_ordre_fort_estime"] = strong
    report.summary["ch6_ordre_faible_estime"] = weak

    report.tables["ch6_var_es_monte_carlo"] = monte_carlo_var_es(
        gbm, np.asarray(hmm.next_day), rng, n_paths=n_paths
    )
    report.summary["loi_regime_lendemain"] = hmm.next_day

    # Ré-estimation : un HMM 1D à 3 états (rendement seul) calibré sur l'apprentissage,
    # simulé puis ré-estimé. Avec 7 états multivariés, le rendement seul ne suffirait
    # pas à identifier les états : on teste la méthode sur un modèle identifiable.
    r_fit = hmm.split.y_fit[RETURN].to_numpy().reshape(-1, 1)
    kwargs: dict[str, Any] = {
        "n_iter": config.hmm.n_iter,
        "tol": config.hmm.tol,
        "min_covar": config.hmm.min_covar,
    }
    for n_states in RECOVERY_STATES:
        try:
            m1 = fit_gaussian_hmm(r_fit, n_states, config.hmm.restarts_seeds, **kwargs).model
            gbm1d = RegimeSwitchingGBM.from_log_return_moments(
                m1.means_[:, 0], np.sqrt(m1.covars_[:, 0, 0]), m1.transmat_, m1.startprob_
            )
            report.tables["ch6_recuperation_parametres"] = parameter_recovery(
                gbm1d, rng, n_days=len(r_fit), seeds=config.hmm.restarts_seeds, **kwargs
            )
        except NoConvergedModelError as exc:
            LOGGER.warning("Récupération des paramètres à %d états impossible : %s", n_states, exc)
            continue
        report.summary["ch6_recuperation_nb_etats"] = n_states
        break
    else:
        report.summary["ch6_recuperation_nb_etats"] = None


def _var_section(hmm: AssetResult, report: StochasticReport) -> None:
    r = hmm.split.y_all[RETURN]
    periods = hmm.probabilities["periode"]
    pred = hmm.probabilities[[c for c in hmm.probabilities.columns if c.startswith("pred_")]]
    means = hmm.regimes["Rendement"].to_numpy()
    sds = hmm.regimes["volatilite_rendement"].to_numpy()
    rows = []
    for p in TAIL_PROBS:
        candidates = {
            "hmm": predictive_var(pred, means, sds, p)["VaR"],
            "gaussienne_365j": rolling_gaussian_var(r, ROLLING_WINDOW, p),
            "historique_365j": rolling_historical_var(r, ROLLING_WINDOW, p),
        }
        for name, var in candidates.items():
            for period in ("validation", "test"):
                mask = periods == period
                rows.append(
                    {
                        "niveau": 1 - p,
                        "methode": name,
                        "periode": period,
                        **var_backtest(r[mask], var[mask], p),
                    }
                )
    report.tables["risque_backtest_var"] = pd.DataFrame(rows).set_index(
        ["niveau", "methode", "periode"]
    )


def run_stochastic_asset(
    config: ProjectConfig, ticker: str, hmm: AssetResult | None = None, n_paths: int = 20_000
) -> StochasticReport:
    hmm = hmm or run_asset(config, ticker)
    rng = np.random.default_rng(config.seed)
    report = StochasticReport(ticker=ticker)
    _brownian_section(hmm, report)
    _stopping_section(hmm, report, rng)
    _simulation_section(config, hmm, report, rng, n_paths)
    _var_section(hmm, report)
    report.tables["regimes"] = regime_table(
        hmm.fit.model, hmm.split.scaler, hmm.split.feature_names
    )
    return report


def write_outputs(config: ProjectConfig, report: StochasticReport) -> Path:
    out_dir = resolve_in_project(f"{OUTPUT_DIR}/{report.ticker}", config.root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ignore = resolve_in_project("outputs/.gitignore", config.root)
    if not ignore.exists():
        ignore.write_text("*\n!.gitignore\n", encoding="utf-8")
    for name, table in report.tables.items():
        table.to_csv(out_dir / f"{name}.csv")
    (out_dir / "summary.json").write_text(
        json.dumps({"ticker": report.ticker, **report.summary}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse stochastique (ch. 1, 3, 5, 6).")
    parser.add_argument("--config", default=None, help="chemin relatif du YAML")
    parser.add_argument("--ticker", action="append", help="actif(s) à traiter (défaut : tous)")
    parser.add_argument("--n-paths", type=int, default=20_000, help="trajectoires Monte-Carlo")
    args = parser.parse_args(argv)
    if args.n_paths < 100:
        parser.error("--n-paths doit être >= 100")

    config = load_config(args.config)
    tickers = args.ticker or list(config.data.assets)
    unknown = set(tickers) - set(config.data.assets)
    if unknown:
        parser.error(f"Actif(s) non déclaré(s) dans la configuration : {sorted(unknown)}")

    status = 0
    for ticker in tickers:
        try:
            report = run_stochastic_asset(config, ticker, n_paths=args.n_paths)
        except FileNotFoundError as exc:
            LOGGER.warning("%s ignoré : %s", ticker, exc)
            status = 1
            continue
        out = write_outputs(config, report)
        LOGGER.info("%s : %d tableaux écrits dans %s", ticker, len(report.tables), out)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
