"""Backtest des stratégies HMM, RSI, MACD et combinée contre Buy & Hold.

Protocole (sans fuite d'information) :

1. le HMM est estimé sur l'apprentissage (≤ 2022) par :mod:`train_hmm` ;
2. la position du jour t utilise ``pred_k`` = P(S_t = k | F_{t-1}) et les
   indicateurs de la veille ;
3. le seul hyperparamètre de la stratégie HMM (le seuil de rendement attendu) est
   choisi sur la **validation** (2023-2024) par le Sharpe net ;
4. le **test** (≥ 2025) n'est regardé qu'une fois, à la fin, avec ce seuil figé ;
5. le Sharpe dégonflé (DSR) tient compte du nombre de configurations essayées.

Sorties dans ``outputs/backtest/<ticker>/`` (ignoré par Git) : ``metrics.csv``,
``daily.csv`` (positions et valeurs de chaque stratégie), ``threshold_selection.csv``
et ``summary.json``.

Usage : ``python -m hmm_crypto.pipelines.backtest_hmm [--ticker BTC-USD]``
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hmm_crypto.backtest.engine import CostModel, run_backtest, simple_returns
from hmm_crypto.backtest.metrics import deflated_sharpe, performance, sharpe_per_period
from hmm_crypto.backtest.strategies import (
    buy_and_hold,
    combine_and,
    hmm_expected_return,
    macd_trend,
    rsi_mean_reversion,
)
from hmm_crypto.config import ProjectConfig, load_config
from hmm_crypto.features import RETURN
from hmm_crypto.indicators import macd, rsi
from hmm_crypto.logging_utils import get_logger
from hmm_crypto.paths import resolve_in_project
from hmm_crypto.pipelines.train_hmm import AssetResult, load_clean, run_asset

LOGGER = get_logger(__name__)
OUTPUT_DIR = "outputs/backtest"
PERIODS = ("validation", "test")


@dataclass(frozen=True)
class BacktestReport:
    ticker: str
    metrics: pd.DataFrame
    daily: pd.DataFrame
    threshold_selection: pd.DataFrame
    chosen_threshold: float
    deflated_sharpe_test: float


def _pred_columns(probabilities: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in probabilities.columns if c.startswith("pred_")]
    return probabilities[cols]


def build_positions(
    config: ProjectConfig, hmm: AssetResult, close: pd.Series, threshold: float
) -> dict[str, pd.Series]:
    """Positions de toutes les stratégies sur l'index des probabilités HMM."""
    index = hmm.probabilities.index
    ind = config.indicators
    # Indicateurs calculés sur tout l'historique propre (y compris avant le premier
    # jour du HMM) pour qu'ils soient « chauds » ; puis alignés.
    macd_frame = macd(close, ind.macd_fast, ind.macd_slow, ind.macd_signal)
    rsi_values = rsi(close, ind.rsi_window)
    pos_macd = macd_trend(macd_frame).reindex(index).fillna(0.0)
    pos_rsi = rsi_mean_reversion(rsi_values, ind.rsi_lower, ind.rsi_upper).reindex(index)
    state_means = hmm.regimes[RETURN].to_numpy()
    pos_hmm = hmm_expected_return(_pred_columns(hmm.probabilities), state_means, threshold)
    return {
        "buy_and_hold": buy_and_hold(index),
        "hmm": pos_hmm,
        "macd": pos_macd,
        "rsi": pos_rsi.fillna(0.0),
        "hmm_et_macd": combine_and(pos_hmm, pos_macd),
    }


def _evaluate(
    positions: pd.Series, returns: pd.Series, period_mask: pd.Series, costs: CostModel
) -> pd.DataFrame:
    """Backtest restreint à une période (on part à plat au premier jour)."""
    return run_backtest(positions[period_mask], returns[period_mask], costs)


def select_threshold(
    config: ProjectConfig, hmm: AssetResult, returns: pd.Series, costs: CostModel
) -> pd.DataFrame:
    """Sharpe net de la stratégie HMM pour chaque seuil, sur la validation seulement."""
    periods = hmm.probabilities["periode"]
    mask = periods == "validation"
    state_means = hmm.regimes[RETURN].to_numpy()
    pred = _pred_columns(hmm.probabilities)
    rows = []
    for threshold in config.backtest.hmm_thresholds:
        pos = hmm_expected_return(pred, state_means, threshold)
        bt = _evaluate(pos, returns, mask, costs)
        perf = performance(bt, config.backtest.periods_per_year)
        rows.append({"seuil": threshold, **perf})
    return pd.DataFrame(rows).set_index("seuil")


def run_backtest_asset(
    config: ProjectConfig, ticker: str, hmm: AssetResult | None = None
) -> BacktestReport:
    hmm = hmm or run_asset(config, ticker)
    clean = load_clean(config, ticker)
    close = clean["Close"]
    index = hmm.probabilities.index
    returns = simple_returns(close).reindex(index)
    if returns.isna().any():
        raise ValueError("Rendements manquants sur l'index du HMM")
    costs = CostModel(config.backtest.fees_bps, config.backtest.slippage_bps)
    periods = hmm.probabilities["periode"]

    selection = select_threshold(config, hmm, returns, costs)
    chosen = float(selection.index.to_numpy()[int(np.nanargmax(selection["sharpe"].to_numpy()))])
    LOGGER.info("%s : seuil HMM retenu sur la validation = %.2f %%", ticker, chosen)

    positions = build_positions(config, hmm, close, chosen)
    rows: list[dict[str, Any]] = []
    daily: dict[str, pd.Series] = {"rendement_actif": returns, "periode": periods}
    test_nets: dict[str, pd.Series] = {}
    for name, pos in positions.items():
        daily[f"position_{name}"] = pos
        for period in PERIODS:
            bt = _evaluate(pos, returns, periods == period, costs)
            rows.append(
                {
                    "strategie": name,
                    "periode": period,
                    **performance(bt, config.backtest.periods_per_year),
                }
            )
            if period == "test":
                test_nets[name] = bt["gain_net"]
                daily[f"valeur_test_{name}"] = bt["valeur"]

    # DSR de la stratégie HMM : N essais = seuils testés + autres stratégies comparées.
    trial_sharpes = list(selection["sharpe"] / np.sqrt(config.backtest.periods_per_year))
    trial_sharpes += [sharpe_per_period(s) for k, s in test_nets.items() if k != "hmm"]
    dsr = deflated_sharpe(test_nets["hmm"], trial_sharpes)

    metrics = pd.DataFrame(rows).set_index(["strategie", "periode"])
    return BacktestReport(
        ticker=ticker,
        metrics=metrics,
        daily=pd.DataFrame(daily),
        threshold_selection=selection,
        chosen_threshold=chosen,
        deflated_sharpe_test=dsr,
    )


def write_outputs(config: ProjectConfig, report: BacktestReport) -> Path:
    out_dir = resolve_in_project(f"{OUTPUT_DIR}/{report.ticker}", config.root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ignore = resolve_in_project("outputs/.gitignore", config.root)
    if not ignore.exists():
        ignore.write_text("*\n!.gitignore\n", encoding="utf-8")
    report.metrics.to_csv(out_dir / "metrics.csv")
    report.daily.to_csv(out_dir / "daily.csv")
    report.threshold_selection.to_csv(out_dir / "threshold_selection.csv")
    summary = {
        "ticker": report.ticker,
        "seuil_hmm_choisi_sur_validation": report.chosen_threshold,
        "deflated_sharpe_hmm_test": report.deflated_sharpe_test,
        "frais_bps": config.backtest.fees_bps,
        "glissement_bps": config.backtest.slippage_bps,
        "convention": "position[t] décidée avec F_{t-1} (pred_k, indicateurs de la veille)",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest HMM / RSI / MACD vs Buy & Hold.")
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
            report = run_backtest_asset(config, ticker)
        except FileNotFoundError as exc:
            LOGGER.warning("%s ignoré : %s", ticker, exc)
            status = 1
            continue
        out = write_outputs(config, report)
        cols = ["rendement_total", "sharpe", "sortino", "max_drawdown", "nb_transactions"]
        with pd.option_context("display.width", 160, "display.precision", 3):
            LOGGER.info("%s (résultats dans %s)\n%s", ticker, out, report.metrics[cols])
        LOGGER.info("%s : Sharpe dégonflé HMM (test) = %.3f", ticker, report.deflated_sharpe_test)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
