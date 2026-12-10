"""Pipeline d'entraînement HMM : données brutes -> régimes filtrés, sans fuite.

Étapes par actif :

1. lecture du CSV brut (jamais modifié), validation OHLCV, nettoyage ;
2. variables d'observation causales ;
3. découpage chronologique, scaler ajusté sur l'apprentissage seulement ;
4. (option ``--select``) comparaison des nombres d'états : BIC + log-score de validation ;
5. ajustement du HMM retenu (``hmm.selected_states``) sur l'apprentissage ;
6. filtrage de **toute** la série continue (apprentissage + validation + test) :
   les probabilités de la date t n'utilisent que x_0..x_t.

Sorties (dossier ``outputs/hmm/<ticker>/``, ignoré par Git) :

- ``probabilities.csv`` : ``pred_k`` = P(S_t=k | F_{t-1}) (à utiliser pour décider
  la position du jour t), ``filt_k`` = P(S_t=k | F_t), ``smooth_k`` et ``viterbi``
  (a posteriori, **interdits** pour le trading, fournis pour l'analyse) ;
- ``regimes.csv`` : moyennes, volatilité, persistance, durée, poids stationnaire ;
- ``params.json`` : paramètres du modèle et du scaler (pas de pickle : un pickle
  peut exécuter du code au chargement) ;
- ``selection.csv`` si ``--select``.

Usage : ``python -m hmm_crypto.pipelines.train_hmm [--select] [--ticker BTC-USD]``
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hmm_crypto.config import ProjectConfig, load_config
from hmm_crypto.data import clean_ohlcv, load_raw_ohlcv, validate_ohlcv
from hmm_crypto.features import hmm_observations
from hmm_crypto.hmm.gaussian_hmm import (
    FitResult,
    filter_states,
    fit_gaussian_hmm,
    model_log_params,
    regime_table,
    select_n_states,
)
from hmm_crypto.hmm.inference import (
    forward_backward,
    gaussian_log_emissions,
    predict_next_state,
    viterbi,
)
from hmm_crypto.logging_utils import get_logger
from hmm_crypto.paths import resolve_in_project
from hmm_crypto.reproducibility import set_global_seed
from hmm_crypto.splits import ChronologicalSplit, chronological_split

LOGGER = get_logger(__name__)
OUTPUT_DIR = "outputs/hmm"


@dataclass(frozen=True)
class AssetResult:
    ticker: str
    split: ChronologicalSplit
    fit: FitResult
    probabilities: pd.DataFrame
    regimes: pd.DataFrame
    log_scores: dict[str, float]
    next_day: list[float]
    selection: pd.DataFrame | None = None


def _fit_kwargs(config: ProjectConfig) -> dict[str, Any]:
    h = config.hmm
    return {
        "covariance_type": h.covariance_type,
        "n_iter": h.n_iter,
        "tol": h.tol,
        "min_covar": h.min_covar,
    }


def load_clean(config: ProjectConfig, ticker: str) -> pd.DataFrame:
    """CSV brut -> validation -> lignes admissibles triées."""
    raw = load_raw_ohlcv(config, ticker)
    report = validate_ohlcv(raw, ticker, config.data.start, config.data.end_inclusive)
    LOGGER.info(report.summary())
    return clean_ohlcv(raw, report)


def prepare_split(config: ProjectConfig, ticker: str) -> ChronologicalSplit:
    clean = load_clean(config, ticker)
    y = hmm_observations(
        clean,
        with_volatility=config.features.with_volatility,
        volatility_window=config.features.volatility_window,
        extra=config.features.extra,
        rsi_window=config.indicators.rsi_window,
        macd_fast=config.indicators.macd_fast,
        macd_slow=config.indicators.macd_slow,
    )
    return chronological_split(y, config.splits)


def _period_labels(split: ChronologicalSplit) -> list[str]:
    return (
        ["fit"] * len(split.y_fit)
        + ["validation"] * len(split.y_val)
        + ["test"] * len(split.y_test)
    )


def run_asset(config: ProjectConfig, ticker: str, select: bool = False) -> AssetResult:
    """Exécute le pipeline pour un actif et renvoie tous les résultats en mémoire."""
    set_global_seed(config.seed)
    split = prepare_split(config, ticker)
    kwargs = _fit_kwargs(config)
    seeds = config.hmm.restarts_seeds

    selection = None
    if select:
        selection, _ = select_n_states(
            split.x_fit, split.x_val, config.hmm.n_states_grid, seeds, **kwargs
        )
    n_states = config.hmm.selected_states.get(ticker, config.hmm.n_states_grid[0])
    fit = fit_gaussian_hmm(split.x_fit, n_states, seeds, **kwargs)
    model = fit.model

    x_all = split.x_all
    fwd = filter_states(model, x_all)
    log_pi, log_a = model_log_params(model)
    log_b = gaussian_log_emissions(x_all, model.means_, model.covars_)
    smoothed = forward_backward(log_pi, log_a, log_b)
    path, _ = viterbi(log_pi, log_a, log_b)

    index = split.y_all.index
    cols: dict[str, Any] = {"periode": _period_labels(split)}
    for k in range(n_states):
        cols[f"pred_{k}"] = fwd.predicted[:, k]
    for k in range(n_states):
        cols[f"filt_{k}"] = fwd.filtered[:, k]
    cols["regime_filtre"] = fwd.filtered.argmax(axis=1)
    cols["log_score"] = fwd.log_scales
    for k in range(n_states):
        cols[f"smooth_{k}"] = smoothed[:, k]
    cols["viterbi"] = path
    probabilities = pd.DataFrame(cols, index=index)

    n_fit, n_val = len(split.y_fit), len(split.y_val)
    log_scores = {
        "fit": float(fwd.log_scales[:n_fit].mean()),
        "validation": float(fwd.log_scales[n_fit : n_fit + n_val].mean()),
        "test": float(fwd.log_scales[n_fit + n_val :].mean()),
    }
    next_day = predict_next_state(fwd.filtered[-1], model.transmat_).tolist()
    regimes = regime_table(model, split.scaler, split.feature_names)
    LOGGER.info(
        "%s : %d états (graine %d, %d graines convergées), log-score/jour %s",
        ticker,
        n_states,
        fit.seed,
        fit.n_converged_seeds,
        {k: round(v, 4) for k, v in log_scores.items()},
    )
    return AssetResult(
        ticker=ticker,
        split=split,
        fit=fit,
        probabilities=probabilities,
        regimes=regimes,
        log_scores=log_scores,
        next_day=next_day,
        selection=selection,
    )


def _params_dict(result: AssetResult) -> dict[str, Any]:
    m = result.fit.model
    return {
        "ticker": result.ticker,
        "n_states": result.fit.n_states,
        "features": result.split.feature_names,
        "seed": result.fit.seed,
        "n_iter": result.fit.n_iter,
        "log_likelihood_fit": result.fit.log_likelihood,
        "aic_fit": result.fit.aic,
        "bic_fit": result.fit.bic,
        "log_scores_per_day": result.log_scores,
        "periods": {
            name: [str(part.index.min().date()), str(part.index.max().date())]
            for name, part in (
                ("fit", result.split.y_fit),
                ("validation", result.split.y_val),
                ("test", result.split.y_test),
            )
        },
        "next_day_state_probabilities": result.next_day,
        "startprob": m.startprob_.tolist(),
        "transmat": m.transmat_.tolist(),
        "means_scaled": m.means_.tolist(),
        "covars_scaled": m.covars_.tolist(),
        "scaler_mean": result.split.scaler.mean_.tolist(),
        "scaler_scale": result.split.scaler.scale_.tolist(),
    }


def write_outputs(config: ProjectConfig, result: AssetResult) -> Path:
    out_dir = resolve_in_project(f"{OUTPUT_DIR}/{result.ticker}", config.root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ignore = resolve_in_project("outputs/.gitignore", config.root)
    if not ignore.exists():
        ignore.write_text("*\n!.gitignore\n", encoding="utf-8")
    result.probabilities.to_csv(out_dir / "probabilities.csv")
    result.regimes.to_csv(out_dir / "regimes.csv")
    if result.selection is not None:
        result.selection.to_csv(out_dir / "selection.csv")
    (out_dir / "params.json").write_text(
        json.dumps(_params_dict(result), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entraîne le HMM et filtre les régimes.")
    parser.add_argument("--config", default=None, help="chemin relatif du YAML")
    parser.add_argument("--ticker", action="append", help="actif(s) à traiter (défaut : tous)")
    parser.add_argument("--select", action="store_true", help="compare aussi les nb d'états")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    tickers = args.ticker or list(config.data.assets)
    unknown = set(tickers) - set(config.data.assets)
    if unknown:
        parser.error(f"Actif(s) non déclaré(s) dans la configuration : {sorted(unknown)}")

    status = 0
    for ticker in tickers:
        try:
            result = run_asset(config, ticker, select=args.select)
        except FileNotFoundError as exc:
            LOGGER.warning("%s ignoré : %s (lancer collecte_donnees.py)", ticker, exc)
            status = 1
            continue
        out = write_outputs(config, result)
        LOGGER.info("%s : résultats écrits dans %s", ticker, out.relative_to(config.root))
        with pd.option_context("display.width", 140, "display.precision", 3):
            LOGGER.info("\n%s", result.regimes)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
