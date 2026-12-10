"""Ré-entraînement glissant (*walk-forward*) du HMM et du LSTM-HMM.

Problème corrigé : un modèle estimé une fois sur 2018-2022 garde le niveau de
volatilité de cette période et surestime le risque des années plus calmes. Ici, on
ré-estime le modèle tous les R jours avec les seules données passées.

Protocole (fixé avant les résultats) :

1. Blocs de R jours couvrant la validation puis le test. Au début τ d'un bloc : fenêtre
   d'apprentissage [τ - W, τ - 1] (W = toute l'histoire si ``expanding``), scaler et
   HMM ré-estimés sur cette fenêtre, nombre d'états fixé (choix initial du protocole).
2. Le filtre repart du début de la fenêtre et traverse le bloc : la prédiction du jour t
   n'utilise que les observations jusqu'à t-1. **Aucune information future.**
3. Les log-scores sont ramenés aux unités d'origine (ln p(y) = ln p(x) - Σ ln s_j) pour
   être comparables d'un bloc et d'un modèle à l'autre.
4. Réglages (R, W) choisis **sur la validation avec le HMM** par le QLIKE (prévision de
   la volatilité du rendement, mesure de l'équipe), puis appliqués au LSTM-HMM.
5. LSTM-HMM : ensemble de graines ; dans chaque fenêtre, arrêt anticipé sur ses
   ``INNER_VALIDATION`` derniers jours (validation interne, chronologique).

Usage : ``python -m hmm_crypto.pipelines.walk_forward [--ticker BTC-USD] [--no-lstm]``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

from hmm_crypto.config import ProjectConfig, load_config
from hmm_crypto.evaluation.macro_regimes import macro_mapping, panic_threshold
from hmm_crypto.evaluation.regime_metrics import (
    aggregate_probabilities,
    best_threshold,
    next_regime_accuracy,
    transition_events,
    transition_metrics_from_score,
    transition_probability,
)
from hmm_crypto.features import RETURN, macd_percent
from hmm_crypto.hmm.gaussian_hmm import (
    NoConvergedModelError,
    filter_states,
    fit_gaussian_hmm,
    regime_table,
)
from hmm_crypto.indicators import rsi
from hmm_crypto.logging_utils import get_logger
from hmm_crypto.paths import resolve_in_project
from hmm_crypto.pipelines.regime_prediction import period_labels, select_model
from hmm_crypto.pipelines.train_hmm import load_clean

LOGGER = get_logger(__name__)
OUTPUT_DIR = "outputs/walk_forward"
REFIT_GRID = (30, 90)
WINDOW_GRID: tuple[int | None, ...] = (None, 1095)  # None = toute l'histoire
LSTM_SEEDS = (42, 1, 2)
INNER_VALIDATION = 180
PERIODS = ("validation", "test")


@dataclass
class BlockOutput:
    """Prédictions d'un bloc (une ligne par jour du bloc)."""

    mean: np.ndarray  # E[r_t | F_{t-1}]
    second: np.ndarray  # E[r_t² | F_{t-1}]
    log_score: np.ndarray  # ln p(y_t | F_{t-1}), unités d'origine
    return_score: np.ndarray  # ln p(r_t | F_{t-1})
    pred_macro: np.ndarray
    filt_macro: np.ndarray
    score_macro: np.ndarray


@dataclass
class WalkForwardResult:
    name: str
    index: pd.DatetimeIndex
    data: dict[str, np.ndarray] = field(default_factory=dict)


def _return_moments(
    pred: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    scaler: StandardScaler,
    i: int,
    log_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = means[:, i] * scaler.scale_[i] + scaler.mean_[i]
    sd = np.sqrt(covars[:, i, i]) * scaler.scale_[i]
    sd_t = sd[None, :] * (np.exp(log_scale) if log_scale is not None else 1.0)
    first = pred @ mu
    second = (pred * (sd_t**2 + mu[None, :] ** 2)).sum(axis=1)
    return first, second, mu, sd_t


def _block_from_model(
    y_hist: pd.DataFrame,
    n_block: int,
    scaler: StandardScaler,
    filtered: np.ndarray,
    predicted: np.ndarray,
    transmat: np.ndarray,
    log_scales_std: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    mapping: list[int],
    log_scale: np.ndarray | None = None,
) -> BlockOutput:
    """Garde les ``n_block`` derniers jours d'un filtrage commencé au début de la fenêtre."""
    names = list(y_hist.columns)
    i = names.index(RETURN)
    sl = slice(len(y_hist) - n_block, len(y_hist))
    first, second, mu, sd_t = _return_moments(predicted, means, covars, scaler, i, log_scale)
    r = y_hist[RETURN].to_numpy()
    with np.errstate(divide="ignore"):
        ret_score = logsumexp(
            np.log(predicted) + norm.logpdf(r[:, None], mu[None, :], sd_t), axis=1
        )
    jacobian = float(np.sum(np.log(scaler.scale_)))
    return BlockOutput(
        mean=first[sl],
        second=second[sl],
        log_score=(log_scales_std - jacobian)[sl],
        return_score=np.asarray(ret_score)[sl],
        pred_macro=aggregate_probabilities(predicted, mapping, 3)[sl],
        filt_macro=aggregate_probabilities(filtered, mapping, 3)[sl],
        score_macro=transition_probability(filtered, transmat, mapping)[sl],
    )


def _fit_hmm(config: ProjectConfig, x_train: np.ndarray, n_states: int) -> Any:
    h = config.hmm
    return fit_gaussian_hmm(
        x_train,
        n_states,
        h.restarts_seeds,
        covariance_type=h.covariance_type,
        n_iter=h.n_iter,
        tol=h.tol,
        min_covar=h.min_covar,
    ).model


def hmm_block(
    config: ProjectConfig,
    y_train: pd.DataFrame,
    y_hist: pd.DataFrame,
    n_block: int,
    n_states: int,
    previous: Any = None,
) -> tuple[BlockOutput, Any]:
    scaler = StandardScaler().fit(y_train)
    try:
        model = _fit_hmm(config, np.asarray(scaler.transform(y_train)), n_states)
    except NoConvergedModelError:
        if previous is None:
            raise
        LOGGER.warning("Bloc non convergé : modèle précédent conservé")
        model, scaler = previous
    fwd = filter_states(model, np.asarray(scaler.transform(y_hist)))
    table = regime_table(model, scaler, list(y_train.columns))
    mapping = macro_mapping(table, panic_threshold(y_train))
    block = _block_from_model(
        y_hist,
        n_block,
        scaler,
        fwd.filtered,
        fwd.predicted,
        model.transmat_,
        fwd.log_scales,
        model.means_,
        model.covars_,
        mapping,
    )
    return block, (model, scaler)


def lstm_block(
    config: ProjectConfig,
    y_train: pd.DataFrame,
    y_hist: pd.DataFrame,
    extra_hist: pd.DataFrame,
    n_block: int,
    n_states: int,
    seeds: Sequence[int],
    hidden: int = 8,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
) -> BlockOutput:
    """Ensemble de LSTM-HMM ré-entraînés sur la fenêtre, en deux temps.

    1. Choix du nombre d'époques e* : HMM et scaler ajustés sur la fenêtre **privée de
       ses** ``INNER_VALIDATION`` **derniers jours**, LSTM arrêté au meilleur score sur
       ces jours-là (que ni le HMM ni le LSTM n'ont vus).
    2. Modèle final : HMM et scaler ré-estimés sur toute la fenêtre, LSTM entraîné
       exactement e* époques, puis prédiction du bloc. e* = 0 redonne le HMM.
    """
    import torch

    from hmm_crypto.deep.lstm_hmm import LSTMHMM, train_lstm_hmm

    n_train = len(y_train)
    inner = min(INNER_VALIDATION, n_train // 4)
    names = list(y_train.columns)

    def inputs(scaler: StandardScaler, ref: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(scaler.transform(y_hist))
        ex = extra_hist.loc[ref.index]
        u = np.column_stack([x, ((extra_hist - ex.mean()) / ex.std(ddof=1)).fillna(0.0).to_numpy()])
        return x, u

    # Étape 1 : e* sur une validation interne jamais vue
    sub = y_train.iloc[: n_train - inner]
    sc1 = StandardScaler().fit(sub)
    x1, u1 = inputs(sc1, sub)
    hmm1 = _fit_hmm(config, np.asarray(sc1.transform(sub)), n_states)
    # Étape 2 : modèle de la fenêtre complète
    sc2 = StandardScaler().fit(y_train)
    x2, u2 = inputs(sc2, y_train)
    hmm2 = _fit_hmm(config, np.asarray(sc2.transform(y_train)), n_states)

    outputs = []
    for seed in seeds:
        torch.manual_seed(seed)
        probe = LSTMHMM(
            hmm1.startprob_,
            hmm1.transmat_,
            hmm1.means_,
            hmm1.covars_,
            n_inputs=u1.shape[1],
            hidden=hidden,
            dynamic_emissions=True,
        )
        chosen = train_lstm_hmm(
            probe,
            x1[: n_train - inner],
            u1[: n_train - inner],
            x1[:n_train],
            u1[:n_train],
            slice(n_train - inner, n_train),
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
        ).best_epoch
        torch.manual_seed(seed)
        model = LSTMHMM(
            hmm2.startprob_,
            hmm2.transmat_,
            hmm2.means_,
            hmm2.covars_,
            n_inputs=u2.shape[1],
            hidden=hidden,
            dynamic_emissions=True,
        )
        if chosen > 0:
            model = train_lstm_hmm(
                model,
                x2[:n_train],
                u2[:n_train],
                x2[:n_train],
                u2[:n_train],
                slice(n_train - inner, n_train),
                epochs=chosen,
                lr=lr,
                weight_decay=weight_decay,
                seed=seed,
                restore_best=False,
            ).model
        out = model.infer(x2, u2)
        covars = model.covariances()
        means = model.means.detach().numpy()
        adapter = SimpleNamespace(
            means_=means, covars_=covars, transmat_=out.transmats[1:n_train].mean(axis=0)
        )
        mapping = macro_mapping(regime_table(adapter, sc2, names), panic_threshold(y_train))
        outputs.append(
            _block_from_model(
                y_hist,
                n_block,
                sc2,
                out.filtered,
                out.predicted,
                out.transmats,
                out.log_scales,
                means,
                covars,
                mapping,
                out.log_scale,
            )
        )
        LOGGER.debug("graine %d : e* = %d", seed, chosen)
    m = len(outputs)

    def avg(attr: str) -> np.ndarray:
        return np.asarray(np.mean([getattr(o, attr) for o in outputs], axis=0))

    def lme(attr: str) -> np.ndarray:
        return np.asarray(
            logsumexp(np.stack([getattr(o, attr) for o in outputs]), axis=0) - np.log(m)
        )

    return BlockOutput(
        mean=avg("mean"),
        second=avg("second"),
        log_score=lme("log_score"),
        return_score=lme("return_score"),
        pred_macro=avg("pred_macro"),
        filt_macro=avg("filt_macro"),
        score_macro=avg("score_macro"),
    )


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def _lstm_task(args: tuple[Any, ...]) -> BlockOutput:
    config, y_train, y_hist, extra_hist, n_block, n_states, seeds = args
    return lstm_block(config, y_train, y_hist, extra_hist, n_block, n_states, seeds)


def lstm_walk_forward(
    config: ProjectConfig,
    y: pd.DataFrame,
    extra: pd.DataFrame,
    start: int,
    refit_every: int,
    window: int | None,
    n_states: int,
    seeds: Sequence[int],
    n_jobs: int = 1,
) -> WalkForwardResult:
    """Même découpage que :func:`walk_forward`, blocs LSTM-HMM exécutés en parallèle
    (les blocs sont indépendants : chacun ne dépend que de sa fenêtre passée)."""
    tasks = []
    for tau in range(start, len(y), refit_every):
        end = min(tau + refit_every, len(y))
        lo = 0 if window is None else max(0, tau - window)
        y_hist = y.iloc[lo:end]
        tasks.append(
            (
                config,
                y.iloc[lo:tau],
                y_hist,
                extra.loc[y_hist.index],
                end - tau,
                n_states,
                tuple(seeds),
            )
        )
    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_worker) as pool:
            chunks = list(pool.map(_lstm_task, tasks))
    else:
        chunks = [_lstm_task(t) for t in tasks]
    result = WalkForwardResult(
        name="lstm_hmm_walk_forward", index=pd.DatetimeIndex(y.index[start:])
    )
    for attr in (
        "mean",
        "second",
        "log_score",
        "return_score",
        "pred_macro",
        "filt_macro",
        "score_macro",
    ):
        result.data[attr] = np.concatenate([getattr(c, attr) for c in chunks])
    return result


def walk_forward(
    name: str,
    y: pd.DataFrame,
    start: int,
    refit_every: int,
    window: int | None,
    block_fn: Callable[[pd.DataFrame, pd.DataFrame, int], BlockOutput],
) -> WalkForwardResult:
    """Applique ``block_fn(y_train, y_hist, n_block)`` sur des blocs de ``refit_every`` jours."""
    chunks: list[BlockOutput] = []
    for tau in range(start, len(y), refit_every):
        end = min(tau + refit_every, len(y))
        lo = 0 if window is None else max(0, tau - window)
        chunks.append(block_fn(y.iloc[lo:tau], y.iloc[lo:end], end - tau))
        LOGGER.info("%s : bloc %s -> %s", name, y.index[tau].date(), y.index[end - 1].date())
    result = WalkForwardResult(name=name, index=pd.DatetimeIndex(y.index[start:]))
    for attr in (
        "mean",
        "second",
        "log_score",
        "return_score",
        "pred_macro",
        "filt_macro",
        "score_macro",
    ):
        result.data[attr] = np.concatenate([getattr(c, attr) for c in chunks])
    return result


def qlike(r: np.ndarray, mean: np.ndarray, var: np.ndarray) -> float:
    v = np.maximum(var, 1e-8)
    return float(np.mean(np.log(v) + (r - mean) ** 2 / v))


def score_result(res: WalkForwardResult, r: pd.Series, periods: pd.Series) -> list[dict[str, Any]]:
    """Volatilité (QLIKE), log-scores, macro-régimes et transitions par période."""
    d = res.data
    var = d["second"] - d["mean"] ** 2
    rr = r.loc[res.index].to_numpy()
    per = periods.loc[res.index].to_numpy()
    vol = np.sqrt(np.maximum(var, 0))
    events = transition_events(d["filt_macro"])
    val = per == "validation"
    thr = best_threshold(d["score_macro"][val], events[val]) if val.any() else 0.5
    rows = []
    for p in PERIODS:
        m = per == p
        if not m.any():
            continue
        acc = next_regime_accuracy(d["filt_macro"], d["pred_macro"], m)
        tr = transition_metrics_from_score(d["score_macro"], events, m, thr)
        rows.append(
            {
                "methode": res.name,
                "periode": p,
                "QLIKE": qlike(rr[m], d["mean"][m], var[m]),
                "corr_vol_prevue_abs_r": float(np.corrcoef(vol[m], np.abs(rr[m]))[0, 1]),
                "vol_prevue_moyenne": float(vol[m].mean()),
                "vol_realisee": float(rr[m].std(ddof=1)),
                "log_score_jour": float(d["log_score"][m].mean()),
                "log_score_rendement": float(d["return_score"][m].mean()),
                "accuracy_macro": acc["accuracy_modele"],
                "accuracy_macro_persistance": acc["accuracy_persistance"],
                "auc_transition_macro": tr["auc"],
                "bss_transition_macro": tr["brier_skill_score"],
            }
        )
    return rows


def baseline_rows(r: pd.Series, periods: pd.Series, fit_mask: pd.Series) -> list[dict[str, Any]]:
    """Références de l'équipe (cellule 70) : volatilité constante et fenêtre 30 jours."""
    rows = []
    rolling_m = r.rolling(30).mean().shift(1)
    rolling_v = r.rolling(30).var().shift(1)
    c_m, c_v = r[fit_mask].mean(), r[fit_mask].var(ddof=1)
    for p in PERIODS:
        m = (periods == p).to_numpy()
        rr = r.to_numpy()[m]
        for name, mean, var in (
            ("constante (equipe)", np.full(m.sum(), c_m), np.full(m.sum(), c_v)),
            ("fenetre_30j (equipe)", rolling_m.to_numpy()[m], rolling_v.to_numpy()[m]),
        ):
            rows.append(
                {
                    "methode": name,
                    "periode": p,
                    "QLIKE": qlike(rr, mean, var),
                    "corr_vol_prevue_abs_r": float(
                        np.nan_to_num(np.corrcoef(np.sqrt(var), np.abs(rr))[0, 1])
                    )
                    if np.std(var) > 0
                    else 0.0,
                    "vol_prevue_moyenne": float(np.sqrt(var).mean()),
                    "vol_realisee": float(rr.std(ddof=1)),
                }
            )
    return rows


def run(
    config: ProjectConfig, ticker: str, with_lstm: bool = True, n_jobs: int = 1
) -> dict[str, Any]:
    _, cand = select_model(config, ticker)
    y = cand.split.y_all
    k = cand.fit.n_states
    periods = pd.Series(period_labels(cand.split), index=y.index)
    r = y[RETURN]
    start = len(cand.split.y_fit)
    tables: dict[str, pd.DataFrame] = {}

    # 1. Choix (R, W) sur la validation, avec le HMM
    grid_rows, best = [], None
    val_only = y.iloc[: start + len(cand.split.y_val)]
    for refit in REFIT_GRID:
        for window in WINDOW_GRID:
            state: dict[str, Any] = {"prev": None}

            def fn(
                yt: pd.DataFrame, yh: pd.DataFrame, n: int, st: dict[str, Any] = state
            ) -> BlockOutput:
                block, st["prev"] = hmm_block(config, yt, yh, n, k, st["prev"])
                return block

            label = f"hmm_R{refit}_W{'tout' if window is None else window}"
            res = walk_forward(label, val_only, start, refit, window, fn)
            row = score_result(res, r, periods)[0]
            grid_rows.append({"refit_jours": refit, "fenetre": window or "toute", **row})
            if best is None or row["QLIKE"] < best[0]:
                best = (row["QLIKE"], refit, window)
    if best is None:
        raise RuntimeError("Grille vide")
    _, refit, window = best
    tables["grille_validation"] = pd.DataFrame(grid_rows)
    LOGGER.info("Réglages retenus sur la validation : R=%d, W=%s", refit, window or "toute")

    # 2. Validation + test avec les réglages retenus
    rows = baseline_rows(r, periods, periods == "fit")
    static = cand.forward
    hmm = cand.fit.model
    sc = cand.split.scaler
    i = cand.split.feature_names.index(RETURN)
    first, second, mu, sd_t = _return_moments(static.predicted, hmm.means_, hmm.covars_, sc, i)
    static_res = WalkForwardResult("hmm_statique", pd.DatetimeIndex(y.index[start:]))
    mapping = macro_mapping(cand.regimes, panic_threshold(cand.split.y_fit))
    with np.errstate(divide="ignore"):
        ret_sc = logsumexp(
            np.log(static.predicted) + norm.logpdf(r.to_numpy()[:, None], mu, sd_t), axis=1
        )
    jac = float(np.sum(np.log(sc.scale_)))
    static_res.data = {
        "mean": first[start:],
        "second": second[start:],
        "log_score": (static.log_scales - jac)[start:],
        "return_score": ret_sc[start:],
        "pred_macro": aggregate_probabilities(static.predicted, mapping, 3)[start:],
        "filt_macro": aggregate_probabilities(static.filtered, mapping, 3)[start:],
        "score_macro": transition_probability(static.filtered, hmm.transmat_, mapping)[start:],
    }
    rows += score_result(static_res, r, periods)

    state2: dict[str, Any] = {"prev": None}

    def hmm_fn(yt: pd.DataFrame, yh: pd.DataFrame, n: int) -> BlockOutput:
        block, state2["prev"] = hmm_block(config, yt, yh, n, k, state2["prev"])
        return block

    rows += score_result(
        walk_forward("hmm_walk_forward", y, start, refit, window, hmm_fn), r, periods
    )

    if with_lstm:
        close = load_clean(config, ticker)["Close"]
        ind = config.indicators
        extra = pd.DataFrame(
            {
                "RSI": rsi(close, ind.rsi_window).reindex(y.index),
                "MACD_pct": macd_percent(close, ind.macd_fast, ind.macd_slow).reindex(y.index),
            }
        )

        res_lstm = lstm_walk_forward(
            config, y, extra, start, refit, window, k, LSTM_SEEDS, n_jobs=n_jobs
        )
        rows += score_result(res_lstm, r, periods)

    tables["comparaison"] = pd.DataFrame(rows).set_index(["periode", "methode"]).sort_index()
    return {
        "tables": tables,
        "summary": {
            "ticker": ticker,
            "n_etats": k,
            "refit_jours": refit,
            "fenetre": window or "toute l'histoire",
            "lstm_graines": list(LSTM_SEEDS) if with_lstm else None,
            "regle": "(R, W) = argmin QLIKE du HMM en validation ; test lu une fois",
        },
    }


def write_outputs(config: ProjectConfig, ticker: str, result: dict[str, Any]) -> Path:
    out_dir = resolve_in_project(f"{OUTPUT_DIR}/{ticker}", config.root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ignore = resolve_in_project("outputs/.gitignore", config.root)
    if not ignore.exists():
        ignore.write_text("*\n!.gitignore\n", encoding="utf-8")
    for name, table in result["tables"].items():
        table.to_csv(out_dir / f"{name}.csv")
    (out_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ré-entraînement glissant HMM / LSTM-HMM.")
    parser.add_argument("--config", default=None, help="chemin relatif du YAML")
    parser.add_argument("--ticker", action="append", help="actif(s) à traiter (défaut : tous)")
    parser.add_argument("--no-lstm", action="store_true", help="HMM seulement (rapide)")
    parser.add_argument("--jobs", type=int, default=1, help="processus pour les blocs LSTM")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    tickers = args.ticker or list(config.data.assets)
    unknown = set(tickers) - set(config.data.assets)
    if unknown:
        parser.error(f"Actif(s) non déclaré(s) dans la configuration : {sorted(unknown)}")
    status = 0
    for ticker in tickers:
        try:
            result = run(config, ticker, with_lstm=not args.no_lstm, n_jobs=max(1, args.jobs))
        except FileNotFoundError as exc:
            LOGGER.warning("%s ignoré : %s", ticker, exc)
            status = 1
            continue
        out = write_outputs(config, ticker, result)
        with pd.option_context(
            "display.width", 220, "display.precision", 3, "display.max_columns", 30
        ):
            LOGGER.info("%s (résultats dans %s)\n%s", ticker, out, result["tables"]["comparaison"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
