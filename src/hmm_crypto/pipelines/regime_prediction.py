"""Prédiction du régime futur et des transitions (objectif du sujet), sans fuite.

Protocole, fixé avant de regarder les résultats :

1. **Candidats** : variables de l'équipe (rendement, amplitude, volume, volatilité
   30 j) + éventuellement RSI et/ou MACD en % (indicateurs cités par le sujet) ;
   nombre d'états K dans ``hmm.n_states_grid``.
2. **Choix de K** pour chaque jeu de variables : BIC minimal sur l'apprentissage
   (exigence du sujet), parmi les ajustements convergés dont chaque état est
   occupé au moins ``MIN_OCCUPATION`` du temps.
3. **Choix du jeu de variables** : meilleur log-score prédictif du *rendement* sur
   la validation (règle de score propre, comparable entre jeux de variables, car
   la cible est la même). L'accuracy de régime n'est **pas** utilisée pour choisir :
   elle se mesure contre les propres régimes du modèle et favoriserait des états
   artificiellement persistants.
4. **Évaluation finale** sur la validation et le test (regardé une seule fois) :
   accuracy du régime de demain (états et macro-régimes) contre la persistance,
   horizons 1 à 10 jours, prédiction des transitions (AUC, Brier, précision,
   rappel avec un seuil choisi sur la validation), backtest des stratégies de
   régime contre Buy & Hold.

Sorties : ``outputs/regimes/<ticker>/`` (CSV + ``summary.json``), ignoré par Git.

Usage : ``python -m hmm_crypto.pipelines.regime_prediction [--ticker BTC-USD]``
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

from hmm_crypto.backtest.engine import CostModel, run_backtest, simple_returns
from hmm_crypto.backtest.metrics import performance
from hmm_crypto.backtest.strategies import (
    buy_and_hold,
    macro_regime_avoid_panic,
    macro_regime_long,
)
from hmm_crypto.config import ProjectConfig, load_config
from hmm_crypto.evaluation.macro_regimes import MACRO_NAMES, macro_mapping, panic_threshold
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
from hmm_crypto.features import RETURN
from hmm_crypto.hmm.gaussian_hmm import (
    FitResult,
    NoConvergedModelError,
    filter_states,
    fit_gaussian_hmm,
    regime_table,
)
from hmm_crypto.hmm.inference import ForwardResult
from hmm_crypto.logging_utils import get_logger
from hmm_crypto.paths import resolve_in_project
from hmm_crypto.pipelines.train_hmm import load_clean, prepare_split
from hmm_crypto.splits import ChronologicalSplit

LOGGER = get_logger(__name__)
OUTPUT_DIR = "outputs/regimes"
CANDIDATE_EXTRAS: tuple[tuple[str, ...], ...] = ((), ("RSI",), ("MACD_pct",), ("RSI", "MACD_pct"))
MIN_OCCUPATION = 0.05
HORIZONS = (1, 2, 5, 10)
PERIODS = ("validation", "test")


@dataclass
class Candidate:
    extra: tuple[str, ...]
    split: ChronologicalSplit
    fit: FitResult
    forward: ForwardResult
    regimes: pd.DataFrame
    metrics: dict[str, float] = field(default_factory=dict)


def with_extra(config: ProjectConfig, extra: Sequence[str]) -> ProjectConfig:
    features = dataclasses.replace(config.features, extra=tuple(extra))
    return dataclasses.replace(config, features=features)


def period_labels(split: ChronologicalSplit) -> np.ndarray:
    """Étiquette de période de chaque jour de la série continue."""
    return np.array(
        ["fit"] * len(split.y_fit)
        + ["validation"] * len(split.y_val)
        + ["test"] * len(split.y_test)
    )


def return_log_scores(candidate: Candidate) -> np.ndarray:
    """ln p(r_t | F_{t-1}) : mélange des lois marginales du rendement, poids pred_k."""
    model, split = candidate.fit.model, candidate.split
    idx = split.feature_names.index(RETURN)
    mu = model.means_[:, idx] * split.scaler.scale_[idx] + split.scaler.mean_[idx]
    sd = np.sqrt(model.covars_[:, idx, idx]) * split.scaler.scale_[idx]
    r = split.y_all[RETURN].to_numpy()
    with np.errstate(divide="ignore"):
        log_pred = np.log(candidate.forward.predicted)
    return np.asarray(logsumexp(log_pred + norm.logpdf(r[:, None], mu, sd), axis=1))


def _fit_candidate(
    config: ProjectConfig, split: ChronologicalSplit, extra: tuple[str, ...], n_states: int
) -> Candidate:
    h = config.hmm
    fit = fit_gaussian_hmm(
        split.x_fit,
        n_states,
        h.restarts_seeds,
        covariance_type=h.covariance_type,
        n_iter=h.n_iter,
        tol=h.tol,
        min_covar=h.min_covar,
    )
    forward = filter_states(fit.model, split.x_all)
    regimes = regime_table(fit.model, split.scaler, split.feature_names)
    return Candidate(extra=extra, split=split, fit=fit, forward=forward, regimes=regimes)


def _validation_metrics(candidate: Candidate) -> dict[str, float]:
    periods = period_labels(candidate.split)
    fit_mask, val_mask = periods == "fit", periods == "validation"
    occupation = candidate.forward.filtered[fit_mask].mean(axis=0)
    acc = next_regime_accuracy(candidate.forward.filtered, candidate.forward.predicted, val_mask)
    trans = transition_metrics(candidate.forward.filtered, candidate.fit.model.transmat_, val_mask)
    return {
        "bic_fit": candidate.fit.bic,
        "occupation_min": float(occupation.min()),
        "log_score_rendement_val": float(return_log_scores(candidate)[val_mask].mean()),
        "accuracy_regime_val": acc["accuracy_modele"],
        "accuracy_persistance_val": acc["accuracy_persistance"],
        "auc_transition_val": trans["auc"],
    }


def select_model(
    config: ProjectConfig,
    ticker: str,
    extras: Sequence[tuple[str, ...]] = CANDIDATE_EXTRAS,
) -> tuple[pd.DataFrame, Candidate]:
    """Applique le protocole de sélection et renvoie le tableau complet + le modèle retenu."""
    rows: list[dict[str, Any]] = []
    best_per_set: list[Candidate] = []
    for extra in extras:
        split = prepare_split(with_extra(config, extra), ticker)
        admissible: list[Candidate] = []
        for k in config.hmm.n_states_grid:
            label = "+".join(("base", *extra))
            try:
                cand = _fit_candidate(config, split, extra, k)
            except NoConvergedModelError:
                rows.append({"variables": label, "n_etats": k, "converge": False})
                continue
            cand.metrics = _validation_metrics(cand)
            ok = cand.metrics["occupation_min"] >= MIN_OCCUPATION
            rows.append(
                {
                    "variables": label,
                    "n_etats": k,
                    "converge": True,
                    "admissible": ok,
                    **cand.metrics,
                }
            )
            if ok:
                admissible.append(cand)
            LOGGER.info("%s K=%d : %s", label, k, {m: round(v, 4) for m, v in cand.metrics.items()})
        if admissible:
            best_per_set.append(min(admissible, key=lambda c: c.metrics["bic_fit"]))
    if not best_per_set:
        raise NoConvergedModelError("Aucun modèle admissible")
    chosen = max(best_per_set, key=lambda c: c.metrics["log_score_rendement_val"])
    table = pd.DataFrame(rows)
    table["retenu_bic"] = False
    for cand in best_per_set:
        label = "+".join(("base", *cand.extra))
        table.loc[
            (table["variables"] == label) & (table["n_etats"] == cand.fit.n_states), "retenu_bic"
        ] = True
    return table.set_index(["variables", "n_etats"]), chosen


@dataclass
class RegimeReport:
    ticker: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


def evaluate(config: ProjectConfig, ticker: str, cand: Candidate) -> RegimeReport:
    """Évaluation finale du modèle retenu sur la validation puis le test."""
    split, fwd, model = cand.split, cand.forward, cand.fit.model
    periods = period_labels(split)
    masks = {p: periods == p for p in PERIODS}
    mapping = macro_mapping(cand.regimes, panic_threshold(split.y_fit))
    filt_m = aggregate_probabilities(fwd.filtered, mapping, 3)
    pred_m = aggregate_probabilities(fwd.predicted, mapping, 3)
    report = RegimeReport(ticker=ticker)

    regimes = cand.regimes.copy()
    regimes.insert(0, "macro_regime", [MACRO_NAMES[g] for g in mapping])
    report.tables["regimes_et_macro"] = regimes

    acc_rows, hor_tables, trans_rows = [], [], []
    score_states = transition_probability(fwd.filtered, model.transmat_)
    score_macro = transition_probability(fwd.filtered, model.transmat_, mapping)
    thr_states = best_threshold(
        score_states[masks["validation"]], transition_events(fwd.filtered)[masks["validation"]]
    )
    thr_macro = best_threshold(
        score_macro[masks["validation"]],
        transition_events(fwd.filtered, mapping)[masks["validation"]],
    )
    for p, m in masks.items():
        for level, (f, pr) in {
            "etats": (fwd.filtered, fwd.predicted),
            "macro_regimes": (filt_m, pred_m),
        }.items():
            acc_rows.append({"periode": p, "niveau": level, **next_regime_accuracy(f, pr, m)})
        for level, mp in {"etats": None, "macro_regimes": mapping}.items():
            h = horizon_accuracy(fwd.filtered, model.transmat_, HORIZONS, m, mapping=mp)
            h.insert(0, "niveau", level)
            h.insert(0, "periode", p)
            hor_tables.append(h)
        trans_rows.append(
            {
                "periode": p,
                "niveau": "etats",
                **transition_metrics(fwd.filtered, model.transmat_, m, thr_states),
            }
        )
        trans_rows.append(
            {
                "periode": p,
                "niveau": "macro_regimes",
                **transition_metrics(fwd.filtered, model.transmat_, m, thr_macro, mapping=mapping),
            }
        )
    report.tables["accuracy_regime"] = pd.DataFrame(acc_rows).set_index(["periode", "niveau"])
    report.tables["accuracy_horizons"] = pd.concat(hor_tables)
    report.tables["transitions"] = pd.DataFrame(trans_rows).set_index(["periode", "niveau"])
    report.tables["confusion_macro_test"] = confusion_table(
        filt_m, pred_m, masks["test"], names=dict(enumerate(MACRO_NAMES))
    )

    # Log-score du rendement contre une gaussienne constante estimée sur l'apprentissage.
    ls = return_log_scores(cand)
    r = split.y_all[RETURN].to_numpy()
    r_fit = split.y_fit[RETURN]
    ls_const = norm.logpdf(r, r_fit.mean(), r_fit.std(ddof=1))
    report.tables["log_score_rendement"] = pd.DataFrame(
        [
            {"periode": p, "hmm": ls[m].mean(), "gaussienne_constante": ls_const[m].mean()}
            for p, m in masks.items()
        ]
    ).set_index("periode")

    # Backtest des stratégies de régime (positions décidées avec F_{t-1}).
    close = load_clean(config, ticker)["Close"]
    returns = simple_returns(close).reindex(split.y_all.index)
    pred_macro_df = pd.DataFrame(pred_m, index=split.y_all.index, columns=list(MACRO_NAMES))
    strategies = {
        "buy_and_hold": buy_and_hold(split.y_all.index),
        "regime_haussier": macro_regime_long(pred_macro_df),
        "regime_hors_panique": macro_regime_avoid_panic(pred_macro_df),
    }
    costs = CostModel(config.backtest.fees_bps, config.backtest.slippage_bps)
    bt_rows = []
    for name, pos in strategies.items():
        for p, m in masks.items():
            mm = pd.Series(m, index=split.y_all.index)
            bt = run_backtest(pos[mm], returns[mm], costs)
            bt_rows.append(
                {
                    "strategie": name,
                    "periode": p,
                    **performance(bt, config.backtest.periods_per_year),
                }
            )
    report.tables["backtest_regimes"] = pd.DataFrame(bt_rows).set_index(["strategie", "periode"])

    report.summary = {
        "ticker": ticker,
        "variables": split.feature_names,
        "n_etats": cand.fit.n_states,
        "graine": cand.fit.seed,
        "seuil_panique_vol30j_pct": panic_threshold(split.y_fit),
        "macro_regime_par_etat": [MACRO_NAMES[g] for g in mapping],
        "seuil_transition_etats_choisi_sur_validation": thr_states,
        "seuil_transition_macro_choisi_sur_validation": thr_macro,
        "regle_selection": "K = argmin BIC (occupation >= 5 %), variables = argmax log-score "
        "du rendement en validation ; test évalué une fois",
    }
    return report


def write_outputs(config: ProjectConfig, report: RegimeReport, selection: pd.DataFrame) -> Path:
    out_dir = resolve_in_project(f"{OUTPUT_DIR}/{report.ticker}", config.root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ignore = resolve_in_project("outputs/.gitignore", config.root)
    if not ignore.exists():
        ignore.write_text("*\n!.gitignore\n", encoding="utf-8")
    selection.to_csv(out_dir / "selection.csv")
    for name, table in report.tables.items():
        table.to_csv(out_dir / f"{name}.csv")
    (out_dir / "summary.json").write_text(
        json.dumps(report.summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prédiction des régimes et des transitions.")
    parser.add_argument("--config", default=None, help="chemin relatif du YAML")
    parser.add_argument("--ticker", action="append", help="actif(s) à traiter (défaut : tous)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    tickers = args.ticker or list(config.data.assets)
    unknown = set(tickers) - set(config.data.assets)
    if unknown:
        parser.error(f"Actif(s) non déclaré(s) dans la configuration : {sorted(unknown)}")

    status = 0
    for ticker in tickers:
        try:
            selection, chosen = select_model(config, ticker)
        except FileNotFoundError as exc:
            LOGGER.warning("%s ignoré : %s", ticker, exc)
            status = 1
            continue
        report = evaluate(config, ticker, chosen)
        out = write_outputs(config, report, selection)
        LOGGER.info(
            "%s : modèle retenu %s, K=%d ; résultats dans %s",
            ticker,
            report.summary["variables"],
            report.summary["n_etats"],
            out,
        )
        with pd.option_context("display.width", 160, "display.precision", 3):
            LOGGER.info("\n%s", report.tables["accuracy_regime"])
            LOGGER.info("\n%s", report.tables["transitions"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
