"""Extension avancée du sujet : LSTM-HMM contre HMM classique.

Protocole (toutes les décisions sur la validation, test lu une seule fois) :

1. **HMM de référence** : celui retenu par :mod:`regime_prediction`.
2. **LSTM-HMM** initialisé sur ce HMM (identique à l'époque 0), entraîné sur
   l'apprentissage seulement. Entrées du LSTM au jour t : observations standardisées,
   RSI et MACD en % (standardisés sur l'apprentissage).
3. **Grille** : taille cachée × émissions statiques/dynamiques × taux d'apprentissage
   × pénalité L2. Arrêt anticipé et choix par le **log-score prédictif par jour en
   validation** (même cible et même échelle que le HMM).
4. **Ensemble** : la configuration retenue est entraînée avec ``ENSEMBLE_SEEDS`` ; les
   modèles partant tous du même HMM, leurs états ont les mêmes étiquettes. Mélange à
   poids égaux : p(x_t | F_{t-1}) = (1/M) Σ_m p_m(x_t | F_{t-1}) ; probabilités d'état
   et de transition moyennées. L'ensemble n'est retenu comme modèle final que s'il bat
   le modèle unique **en validation**.
5. **Évaluation** HMM / LSTM-HMM / ensemble sur la validation et le test : log-score,
   accuracy du régime de demain (contre la persistance), transitions, backtest, et
   dispersion entre graines.

Usage : ``python -m hmm_crypto.pipelines.lstm_hmm_regimes [--ticker BTC-USD]``
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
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
from hmm_crypto.deep.lstm_hmm import LSTMHMM, LSTMHMMOutput, train_lstm_hmm
from hmm_crypto.evaluation.macro_regimes import MACRO_NAMES, macro_mapping, panic_threshold
from hmm_crypto.evaluation.regime_metrics import (
    aggregate_probabilities,
    best_threshold,
    next_regime_accuracy,
    transition_events,
    transition_metrics_from_score,
    transition_probability,
)
from hmm_crypto.features import RETURN, macd_percent
from hmm_crypto.hmm.gaussian_hmm import regime_table
from hmm_crypto.indicators import rsi
from hmm_crypto.logging_utils import get_logger
from hmm_crypto.paths import resolve_in_project
from hmm_crypto.pipelines.regime_prediction import Candidate, period_labels, select_model
from hmm_crypto.pipelines.train_hmm import load_clean

LOGGER = get_logger(__name__)
OUTPUT_DIR = "outputs/lstm_hmm"
HIDDEN_GRID = (8, 16)
DYNAMIC_GRID = (False, True)
LR_GRID = (1e-3, 5e-3)
WEIGHT_DECAY_GRID = (1e-4, 1e-3)
ENSEMBLE_SEEDS = (0, 1, 2, 3, 4)
PERIODS = ("validation", "test")


@dataclass(frozen=True)
class TrainingSettings:
    epochs: int = 300
    lr: float = 5e-3
    weight_decay: float = 1e-3
    dropout: float = 0.1
    patience: int = 25
    max_log_scale: float = 1.0


@dataclass
class LSTMReport:
    ticker: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelView:
    """Quantités prédictives d'un modèle, toutes connues la veille (sauf ``filtered``)."""

    name: str
    filtered: np.ndarray  # P(S_t | F_t)
    predicted: np.ndarray  # P(S_t | F_{t-1})
    filt_macro: np.ndarray
    pred_macro: np.ndarray
    score_states: np.ndarray  # P(état_t ≠ état_{t-1} | F_{t-1})
    score_macro: np.ndarray  # idem pour les macro-régimes
    log_scales: np.ndarray  # ln p(x_t | F_{t-1})
    return_scores: np.ndarray  # ln p(r_t | F_{t-1})


def make_view(
    name: str,
    filtered: np.ndarray,
    predicted: np.ndarray,
    transmat: np.ndarray,
    mapping: list[int],
    log_scales: np.ndarray,
    return_scores: np.ndarray,
) -> ModelView:
    return ModelView(
        name=name,
        filtered=filtered,
        predicted=predicted,
        filt_macro=aggregate_probabilities(filtered, mapping, 3),
        pred_macro=aggregate_probabilities(predicted, mapping, 3),
        score_states=transition_probability(filtered, transmat),
        score_macro=transition_probability(filtered, transmat, mapping),
        log_scales=log_scales,
        return_scores=return_scores,
    )


def ensemble_view(name: str, members: Sequence[ModelView]) -> ModelView:
    """Mélange à poids égaux de modèles aux états alignés."""
    m = len(members)

    def avg(attr: str) -> np.ndarray:
        return np.asarray(np.mean([getattr(v, attr) for v in members], axis=0))

    def log_mean_exp(attr: str) -> np.ndarray:
        stacked = np.stack([getattr(v, attr) for v in members])
        return np.asarray(logsumexp(stacked, axis=0) - np.log(m))

    return ModelView(
        name=name,
        filtered=avg("filtered"),
        predicted=avg("predicted"),
        filt_macro=avg("filt_macro"),
        pred_macro=avg("pred_macro"),
        score_states=avg("score_states"),
        score_macro=avg("score_macro"),
        log_scales=log_mean_exp("log_scales"),
        return_scores=log_mean_exp("return_scores"),
    )


def lstm_inputs(config: ProjectConfig, ticker: str, cand: Candidate) -> np.ndarray:
    """Entrées du LSTM au jour t : observations standardisées, RSI et MACD en %.

    RSI et MACD sont standardisés avec la moyenne et l'écart-type de l'apprentissage.
    """
    close = load_clean(config, ticker)["Close"]
    idx, fit_idx = cand.split.y_all.index, cand.split.y_fit.index
    ind = config.indicators
    extra = pd.DataFrame(
        {
            "RSI": rsi(close, ind.rsi_window).reindex(idx),
            "MACD_pct": macd_percent(close, ind.macd_fast, ind.macd_slow).reindex(idx),
        }
    )
    extra = (extra - extra.loc[fit_idx].mean()) / extra.loc[fit_idx].std(ddof=1)
    return np.column_stack([cand.split.x_all, extra.fillna(0.0).to_numpy()])


def _return_scores(
    cand: Candidate,
    means: np.ndarray,
    covars: np.ndarray,
    predicted: np.ndarray,
    log_scale: np.ndarray | None = None,
) -> np.ndarray:
    """ln p(r_t | F_{t-1}) pour le rendement, éventuellement avec échelle dynamique."""
    sc, names = cand.split.scaler, cand.split.feature_names
    i = names.index(RETURN)
    mu = means[:, i] * sc.scale_[i] + sc.mean_[i]
    sd = np.sqrt(covars[:, i, i]) * sc.scale_[i]
    sd_t = sd[None, :] * (np.exp(log_scale) if log_scale is not None else 1.0)
    r = cand.split.y_all[RETURN].to_numpy()
    with np.errstate(divide="ignore"):
        logp = np.log(predicted) + norm.logpdf(r[:, None], mu[None, :], sd_t)
    return np.asarray(logsumexp(logp, axis=1))


def hmm_view(cand: Candidate) -> ModelView:
    hmm = cand.fit.model
    return make_view(
        "hmm",
        cand.forward.filtered,
        cand.forward.predicted,
        hmm.transmat_,
        macro_mapping(cand.regimes, panic_threshold(cand.split.y_fit)),
        cand.forward.log_scales,
        _return_scores(cand, hmm.means_, hmm.covars_, cand.forward.predicted),
    )


def lstm_view(
    name: str, model: LSTMHMM, out: LSTMHMMOutput, cand: Candidate, fit_mask: np.ndarray
) -> tuple[ModelView, pd.DataFrame]:
    covars = model.covariances()
    means = model.means.detach().numpy()
    adapter = SimpleNamespace(
        means_=means, covars_=covars, transmat_=out.transmats[fit_mask][1:].mean(axis=0)
    )
    table = regime_table(adapter, cand.split.scaler, cand.split.feature_names)
    mapping = macro_mapping(table, panic_threshold(cand.split.y_fit))
    table.insert(0, "macro_regime", [MACRO_NAMES[g] for g in mapping])
    view = make_view(
        name,
        out.filtered,
        out.predicted,
        out.transmats,
        mapping,
        out.log_scales,
        _return_scores(cand, means, covars, out.predicted, out.log_scale),
    )
    return view, table


def evaluate_view(view: ModelView, periods: np.ndarray) -> list[dict[str, Any]]:
    """Métriques sur la validation et le test ; seuils d'alerte choisis sur la validation."""
    val = periods == "validation"
    ev_s = transition_events(view.filtered)
    ev_m = transition_events(view.filt_macro)
    thr_s = best_threshold(view.score_states[val], ev_s[val])
    thr_m = best_threshold(view.score_macro[val], ev_m[val])
    rows = []
    for p in PERIODS:
        m = periods == p
        acc_s = next_regime_accuracy(view.filtered, view.predicted, m)
        acc_m = next_regime_accuracy(view.filt_macro, view.pred_macro, m)
        tr_s = transition_metrics_from_score(view.score_states, ev_s, m, thr_s)
        tr_m = transition_metrics_from_score(view.score_macro, ev_m, m, thr_m)
        rows.append(
            {
                "modele": view.name,
                "periode": p,
                "log_score_jour": float(view.log_scales[m].mean()),
                "log_score_rendement": float(view.return_scores[m].mean()),
                "accuracy_macro": acc_m["accuracy_modele"],
                "accuracy_macro_persistance": acc_m["accuracy_persistance"],
                "accuracy_macro_equilibree": acc_m["accuracy_equilibree_modele"],
                "accuracy_etats": acc_s["accuracy_modele"],
                "accuracy_etats_persistance": acc_s["accuracy_persistance"],
                "auc_transition_macro": tr_m["auc"],
                "bss_transition_macro": tr_m["brier_skill_score"],
                "f1_transition_macro": tr_m["f1"],
                "auc_transition_etats": tr_s["auc"],
                "bss_transition_etats": tr_s["brier_skill_score"],
                "f1_transition_etats": tr_s["f1"],
            }
        )
    return rows


def _train(
    cand: Candidate,
    u_all: np.ndarray,
    hidden: int,
    dynamic: bool,
    seed: int,
    settings: TrainingSettings,
) -> tuple[LSTMHMM, Any]:
    import torch

    hmm, split = cand.fit.model, cand.split
    n_fit, n_val = len(split.y_fit), len(split.y_val)
    torch.manual_seed(seed)
    model = LSTMHMM(
        hmm.startprob_,
        hmm.transmat_,
        hmm.means_,
        hmm.covars_,
        n_inputs=u_all.shape[1],
        hidden=hidden,
        dynamic_emissions=dynamic,
        dropout=settings.dropout,
        max_log_scale=settings.max_log_scale,
    )
    result = train_lstm_hmm(
        model,
        split.x_fit,
        u_all[:n_fit],
        split.x_all,
        u_all,
        slice(n_fit, n_fit + n_val),
        epochs=settings.epochs,
        lr=settings.lr,
        weight_decay=settings.weight_decay,
        patience=settings.patience,
        seed=seed,
    )
    return result.model, result


def _backtest(
    config: ProjectConfig,
    ticker: str,
    cand: Candidate,
    views: list[ModelView],
    periods: np.ndarray,
) -> pd.DataFrame:
    close = load_clean(config, ticker)["Close"]
    idx = cand.split.y_all.index
    returns = simple_returns(close).reindex(idx)
    costs = CostModel(config.backtest.fees_bps, config.backtest.slippage_bps)
    rows = []
    for p in PERIODS:
        m = pd.Series(periods == p, index=idx)
        bt = run_backtest(buy_and_hold(idx)[m], returns[m], costs)
        rows.append(
            {
                "modele": "-",
                "strategie": "buy_and_hold",
                "periode": p,
                **performance(bt, config.backtest.periods_per_year),
            }
        )
    for view in views:
        pred_m = pd.DataFrame(view.pred_macro, index=idx)
        for strat, pos in (
            ("regime_haussier", macro_regime_long(pred_m)),
            ("regime_hors_panique", macro_regime_avoid_panic(pred_m)),
        ):
            for p in PERIODS:
                m = pd.Series(periods == p, index=idx)
                bt = run_backtest(pos[m], returns[m], costs)
                rows.append(
                    {
                        "modele": view.name,
                        "strategie": strat,
                        "periode": p,
                        **performance(bt, config.backtest.periods_per_year),
                    }
                )
    return pd.DataFrame(rows).set_index(["modele", "strategie", "periode"])


def run_lstm_hmm(
    config: ProjectConfig,
    ticker: str,
    settings: TrainingSettings | None = None,
    hidden_grid: tuple[int, ...] = HIDDEN_GRID,
    dynamic_grid: tuple[bool, ...] = DYNAMIC_GRID,
    lr_grid: tuple[float, ...] = LR_GRID,
    weight_decay_grid: tuple[float, ...] = WEIGHT_DECAY_GRID,
    ensemble_seeds: tuple[int, ...] = ENSEMBLE_SEEDS,
) -> LSTMReport:
    base = settings or TrainingSettings()
    _, cand = select_model(config, ticker)
    periods = period_labels(cand.split)
    fit_mask, val_mask = periods == "fit", periods == "validation"
    u_all = lstm_inputs(config, ticker, cand)
    x_all = cand.split.x_all

    # 1. Grille (graine du projet), choix sur la validation
    grid_rows: list[dict[str, Any]] = []
    best: tuple[float, LSTMHMM, dict[str, Any], Any, TrainingSettings] | None = None
    for hidden in hidden_grid:
        for dynamic in dynamic_grid:
            for lr in lr_grid:
                for wd in weight_decay_grid:
                    st = dataclasses.replace(base, lr=lr, weight_decay=wd)
                    model, res = _train(cand, u_all, hidden, dynamic, config.seed, st)
                    row = {
                        "taille_cachee": hidden,
                        "emissions_dynamiques": dynamic,
                        "lr": lr,
                        "l2": wd,
                        "meilleure_epoque": res.best_epoch,
                        "epoques": len(res.history),
                        "log_score_jour_validation": res.best_validation,
                    }
                    grid_rows.append(row)
                    LOGGER.info("LSTM-HMM %s", row)
                    if best is None or res.best_validation > best[0]:
                        best = (res.best_validation, model, row, res, st)
    if best is None:
        raise RuntimeError("Grille LSTM-HMM vide")
    _, single_model, chosen, single_result, chosen_settings = best

    report = LSTMReport(ticker=ticker)
    report.tables["grille"] = pd.DataFrame(grid_rows)
    report.tables["courbe_apprentissage"] = pd.DataFrame(
        single_result.history,
        columns=["log_score_jour_apprentissage", "log_score_jour_validation"],
    ).rename_axis("epoque")

    # 2. Modèle unique retenu + ensemble de graines de la même configuration
    single_out = single_model.infer(x_all, u_all)
    single, single_table = lstm_view("lstm_hmm", single_model, single_out, cand, fit_mask)
    report.tables["regimes_lstm_hmm"] = single_table
    members: list[ModelView] = []
    seed_rows: list[dict[str, Any]] = []
    for seed in ensemble_seeds:
        if seed == config.seed:
            member = single
        else:
            m_s, _ = _train(
                cand,
                u_all,
                chosen["taille_cachee"],
                chosen["emissions_dynamiques"],
                seed,
                chosen_settings,
            )
            member, _ = lstm_view("lstm_hmm", m_s, m_s.infer(x_all, u_all), cand, fit_mask)
        members.append(member)
        seed_rows += [r | {"graine": seed} for r in evaluate_view(member, periods)]
    report.tables["graines"] = pd.DataFrame(seed_rows).set_index(["graine", "periode"])
    ensemble = ensemble_view("lstm_hmm_ensemble", members)

    reference = hmm_view(cand)
    views = [reference, single, ensemble]
    rows = [r for v in views for r in evaluate_view(v, periods)]
    report.tables["comparaison"] = pd.DataFrame(rows).set_index(["modele", "periode"])

    ens_val = float(ensemble.log_scales[val_mask].mean())
    single_val = float(single.log_scales[val_mask].mean())
    final = ensemble if ens_val > single_val else single
    report.tables["backtest"] = _backtest(config, ticker, cand, views, periods)
    report.tables["predictions_modele_final"] = pd.DataFrame(
        final.pred_macro, index=cand.split.y_all.index, columns=list(MACRO_NAMES)
    ).assign(p_transition_macro=final.score_macro, periode=periods)
    report.summary = {
        "ticker": ticker,
        "hmm_reference": {"variables": cand.split.feature_names, "n_etats": cand.fit.n_states},
        "lstm_hmm_retenu": chosen,
        "ensemble_graines": list(ensemble_seeds),
        "modele_final": final.name,
        "log_score_validation": {"modele_unique": single_val, "ensemble": ens_val},
        "entrees_lstm": [*cand.split.feature_names, "RSI", "MACD_pct"],
        "reglages_retenus": chosen_settings.__dict__,
        "regle_selection": (
            "configuration = argmax log-score/jour en validation (arrêt anticipé) ; "
            "ensemble retenu seulement s'il bat le modèle unique en validation ; "
            "test lu une fois"
        ),
    }
    return report


def write_outputs(config: ProjectConfig, report: LSTMReport) -> Path:
    out_dir = resolve_in_project(f"{OUTPUT_DIR}/{report.ticker}", config.root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ignore = resolve_in_project("outputs/.gitignore", config.root)
    if not ignore.exists():
        ignore.write_text("*\n!.gitignore\n", encoding="utf-8")
    for old in out_dir.glob("*.csv"):  # pas de résultats périmés d'un ancien run
        old.unlink()
    for name, table in report.tables.items():
        table.to_csv(out_dir / f"{name}.csv")
    (out_dir / "summary.json").write_text(
        json.dumps(report.summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LSTM-HMM contre HMM (extension du sujet).")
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
            report = run_lstm_hmm(config, ticker)
        except FileNotFoundError as exc:
            LOGGER.warning("%s ignoré : %s", ticker, exc)
            status = 1
            continue
        out = write_outputs(config, report)
        with pd.option_context(
            "display.width", 200, "display.precision", 3, "display.max_columns", 30
        ):
            LOGGER.info("%s (résultats dans %s)\n%s", ticker, out, report.tables["comparaison"].T)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
