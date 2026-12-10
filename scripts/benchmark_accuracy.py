"""Diagnose and upgrade "accuracy" without look-ahead bias.

Separates three incompatible targets the professor's "~80 %" may refer to:

  (a) next-day return *direction*      → naturally ~50 % on real crypto
  (b) next-day *volatility regime*     → the quantity an HMM can actually predict
  (c) simulated hidden-state recovery  → >85 % when the DGP is well-separated

Also compares:
  * feature sets (log_ret+vol_20 vs log-vol / Parkinson / Garman-Klass)
  * 2-state vs 3-state Gaussian HMM
  * Student-t HMM (ν≈3) vs Gaussian HMM
  * legacy 3-state simulation vs Hamilton 2-state simulation

Usage:
    python scripts/benchmark_accuracy.py
    python scripts/benchmark_accuracy.py --assets BTC-USD ETH-USD --out results/accuracy
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from hmm_crypto.data import load_csv
from hmm_crypto.features import build_features
from hmm_crypto.gaussianity import check_normality, hmm_pseudo_residuals
from hmm_crypto.hmm import GaussianHMM
from hmm_crypto.metrics import (
    match_labels,
    viterbi_recovery,
    walk_forward_scores,
)
from hmm_crypto.selection import Standardizer
from hmm_crypto.simulate import (
    RegimeSpec,
    HamiltonSpec,
    regime_overlap_summary,
    simulate_hamilton,
    simulate_market,
)
from hmm_crypto.student_t_hmm import StudentTHMM

log = logging.getLogger("benchmark")

FEATURE_SETS = {
    "log_ret+vol_20": ("log_ret", "vol_20"),
    "log_ret+log_vol_20": ("log_ret", "log_vol_20"),
    "log_ret+log_park_20": ("log_ret", "log_park_vol_20"),
    "log_ret+log_gk_20": ("log_ret", "log_gk_vol_20"),
    "log_ret+log_park_1d": ("log_ret", "log_park_vol_1d"),
    "log_ret+log_gk_1d": ("log_ret", "log_gk_vol_1d"),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("results/accuracy"))
    p.add_argument("--assets", nargs="+", default=["BTC-USD", "ETH-USD"])
    p.add_argument("--train-window", type=int, default=730)
    p.add_argument("--refit-every", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="fewer feature sets / shorter sim for a fast smoke run")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Feature Gaussianity (why log-vol helps)
# --------------------------------------------------------------------------- #
def feature_gaussianity_table(feats: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        if c not in feats:
            continue
        r = check_normality(feats[c].dropna().to_numpy(), c)
        rows.append({
            "feature": c,
            "skewness": r.skewness,
            "excess_kurtosis": r.excess_kurtosis,
            "shapiro_p": r.shapiro_p,
            "student_df": r.student_df,
            "normality_rejected": r.gaussian_rejected,
        })
    return pd.DataFrame(rows).set_index("feature")


# --------------------------------------------------------------------------- #
# Real-asset walk-forward benchmarks
# --------------------------------------------------------------------------- #
def run_asset(name: str, df: pd.DataFrame, args) -> dict:
    feats = build_features(df).dropna()
    log.info("%s: %d feature rows after warmup", name, len(feats))

    feat_sets = FEATURE_SETS
    if args.quick:
        feat_sets = {k: FEATURE_SETS[k] for k in (
            "log_ret+vol_20", "log_ret+log_vol_20", "log_ret+log_park_1d"
        )}

    # --- Gaussianity of candidate features
    gauss_cols = [
        "log_ret", "vol_20", "log_vol_20", "park_vol_20", "log_park_vol_20",
        "gk_vol_20", "log_gk_vol_20", "park_vol_1d", "log_park_vol_1d",
        "gk_vol_1d", "log_gk_vol_1d",
    ]
    gauss = feature_gaussianity_table(feats, gauss_cols)

    n_init = 1 if args.quick else 2
    refit = args.refit_every if not args.quick else max(args.refit_every, 60)
    rows = []
    for fs_name, cols in feat_sets.items():
        for K, emission, factory in [
            (2, "gaussian", lambda s, k=2: GaussianHMM(k, n_init=n_init, random_state=s)),
            (3, "gaussian", lambda s, k=3: GaussianHMM(k, n_init=n_init, random_state=s)),
            (2, "student_t", lambda s, k=2: StudentTHMM(k, df=3.0, n_init=n_init, random_state=s)),
            (3, "student_t", lambda s, k=3: StudentTHMM(k, df=3.0, n_init=n_init, random_state=s)),
        ]:
            log.info("%s | %s | K=%d %s", name, fs_name, K, emission)
            # One walk-forward pass → both (a) direction and (b) vol-regime
            direc, vol = walk_forward_scores(
                feats, cols, n_states=K,
                train_window=args.train_window, refit_every=refit,
                model_factory=factory, random_state=args.seed, n_init=n_init,
            )
            rows.append({
                "asset": name,
                "features": fs_name,
                "K": K,
                "emission": emission,
                "dir_accuracy": direc.accuracy,
                "dir_baseline": direc.baseline,
                "dir_n": direc.n,
                "vol_accuracy": vol.accuracy,
                "vol_baseline": vol.baseline,
                "vol_n": vol.n,
                "vol_hit_high": vol.hit_high_vol,
                "vol_hit_low": vol.hit_low_vol,
                "vol_threshold": vol.threshold,
            })
    return {"walk_forward": pd.DataFrame(rows), "gaussianity": gauss}


def in_sample_pseudo_residual_compare(feats: pd.DataFrame, cols: tuple[str, ...], seed: int) -> pd.DataFrame:
    """Compare Gaussian vs Student-t HMM pseudo-residual kurtosis (diagnostic, in-sample)."""
    Y = feats[list(cols)].dropna()
    # train on 2018-2022 if dates allow, else first 70 %
    if isinstance(Y.index, pd.DatetimeIndex):
        Y_fit = Y.loc[: "2022-12-31"]
        if len(Y_fit) < 200:
            Y_fit = Y.iloc[: int(0.7 * len(Y))]
    else:
        Y_fit = Y.iloc[: int(0.7 * len(Y))]
    X = Standardizer().fit_transform(Y_fit.to_numpy())
    rows = []
    for K in (2, 3):
        g = GaussianHMM(K, n_init=3, random_state=seed).fit(X)
        t = StudentTHMM(K, df=3.0, n_init=3, random_state=seed).fit(X)
        zg = hmm_pseudo_residuals(g, X, feature_idx=0)
        # Student-t predictive CDF mixture → approx via Gaussianisation of PIT under t CDF
        # Use empirical: transform with fitted t CDF mixture then Φ^{-1}
        zt = _student_pseudo_residuals(t, X, feature_idx=0)
        for name, model, z in (("gaussian", g, zg), ("student_t", t, zt)):
            rows.append({
                "K": K,
                "emission": name,
                "loglik_per_obs": model.score(X) / len(X),
                "bic": model.bic(X),
                "pseudo_kurtosis": float(stats.kurtosis(z)),
                "pseudo_skew": float(stats.skew(z)),
                "dfs": list(getattr(model, "dfs_", [np.nan] * K)),
            })
    return pd.DataFrame(rows)


def _student_pseudo_residuals(model: StudentTHMM, X: np.ndarray, feature_idx: int = 0) -> np.ndarray:
    """One-step-ahead PIT pseudo-residuals under Student-t emissions (marginal of feature j)."""
    from scipy.stats import t as student_t, norm
    alpha = model.filter_proba(X)
    prior = np.vstack([model.startprob_, alpha[:-1] @ model.transmat_])
    # Marginal of a component of multivariate-t is univariate-t with same ν and scale = sqrt(Σ_jj)
    mu = model.means_[:, feature_idx]
    scale = np.sqrt(model.covars_[:, feature_idx, feature_idx])
    nu = model.dfs_
    x = X[:, feature_idx]
    # F(x) = sum_k prior_k * F_t(x; ν_k, μ_k, scale_k)
    F = np.zeros(len(X))
    S = np.zeros(len(X))  # survival for right tail
    for k in range(model.n_states):
        F += prior[:, k] * student_t.cdf(x, nu[k], loc=mu[k], scale=scale[k])
        S += prior[:, k] * student_t.sf(x, nu[k], loc=mu[k], scale=scale[k])
    tiny = 1e-300
    return np.where(F <= 0.5, norm.ppf(np.clip(F, tiny, None)), -norm.ppf(np.clip(S, tiny, None)))


# --------------------------------------------------------------------------- #
# Simulations
# --------------------------------------------------------------------------- #
def run_simulations(args) -> pd.DataFrame:
    n = 1500 if args.quick else 2500
    rows = []

    # --- Legacy 3-state: overlapping → low recovery
    for seed in range(3):
        df, truth = simulate_market(n, random_state=args.seed + seed)
        feats = build_features(df).dropna()
        truth = truth.loc[feats.index]
        for fs_name, cols in {
            "log_ret": ("log_ret",),
            "log_ret+vol_20": ("log_ret", "vol_20"),
            "log_ret+log_vol_20": ("log_ret", "log_vol_20"),
            "log_ret+log_park_1d": ("log_ret", "log_park_vol_1d"),
        }.items():
            X = Standardizer().fit_transform(feats[list(cols)].to_numpy())
            model = GaussianHMM(3, n_init=5, random_state=args.seed).fit(X)
            rec = viterbi_recovery(model, X, truth.to_numpy())
            rows.append({
                "dgp": "legacy_3state", "seed": seed, "features": fs_name, "K": 3,
                "emission": "gaussian", "viterbi_acc": rec.accuracy,
                "majority_baseline": rec.majority_baseline,
                "edge_over_majority": rec.accuracy - rec.majority_baseline,
            })

    # --- Hamilton 2-state: well-separated → high recovery
    for seed in range(3):
        df, truth = simulate_hamilton(n, random_state=args.seed + seed)
        feats = build_features(df).dropna()
        truth = truth.loc[feats.index]
        for fs_name, cols in {
            "log_ret": ("log_ret",),
            "log_ret+vol_20": ("log_ret", "vol_20"),
            "log_ret+log_vol_20": ("log_ret", "log_vol_20"),
            "log_ret+log_park_1d": ("log_ret", "log_park_vol_1d"),
        }.items():
            X = Standardizer().fit_transform(feats[list(cols)].to_numpy())
            for emission, factory in [
                ("gaussian", lambda: GaussianHMM(2, n_init=5, random_state=args.seed)),
                ("student_t", lambda: StudentTHMM(2, df=5.0, n_init=5, random_state=args.seed)),
            ]:
                # DGP is Gaussian; Student-t with ν=5 is close and should still recover well
                model = factory().fit(X)
                rec = viterbi_recovery(model, X, truth.to_numpy())
                rows.append({
                    "dgp": "hamilton_2state", "seed": seed, "features": fs_name, "K": 2,
                    "emission": emission, "viterbi_acc": rec.accuracy,
                    "majority_baseline": rec.majority_baseline,
                    "edge_over_majority": rec.accuracy - rec.majority_baseline,
                })
    return pd.DataFrame(rows)


def plot_summary(wf: pd.DataFrame, sim: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Vol-regime accuracy by K / emission (best feature set per cell, mean over assets)
    pivot = (wf.groupby(["K", "emission"])["vol_accuracy"].mean().unstack("emission"))
    pivot.plot(kind="bar", ax=axes[0], rot=0)
    axes[0].axhline(wf["vol_baseline"].mean(), color="gray", ls="--", label="baseline")
    axes[0].set_ylim(0.45, 1.0)
    axes[0].set_ylabel("OOS next-day Low/High-Vol accuracy")
    axes[0].set_title("(b) Volatility-regime accuracy (real crypto)")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")

    # Simulation recovery
    sim_avg = sim.groupby(["dgp", "features"])["viterbi_acc"].mean().unstack("dgp")
    sim_avg.plot(kind="bar", ax=axes[1], rot=25)
    axes[1].axhline(0.85, color="green", ls="--", label="85 % target")
    axes[1].set_ylabel("Viterbi accuracy (matched labels)")
    axes[1].set_title("(c) Simulated state recovery")
    axes[1].legend()
    axes[1].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(out / "accuracy_summary.png", dpi=140)
    plt.close(fig)


def write_latex(wf: pd.DataFrame, sim: pd.DataFrame, gauss: dict[str, pd.DataFrame], out: Path) -> None:
    """Write report/tables snippets for the accuracy upgrade section."""
    tables = Path("report/tables")
    tables.mkdir(parents=True, exist_ok=True)

    def tex_escape(s):
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    # Direction vs vol regime (best configs)
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\begin{tabular}{llrrrr}", r"\toprule",
        r"Actif & Cible & Accuracy & Baseline & $N$ & Interprétation \\",
        r"\midrule",
    ]
    for asset in wf["asset"].unique():
        sub = wf[wf["asset"] == asset]
        # best vol accuracy
        best = sub.loc[sub["vol_accuracy"].idxmax()]
        # direction of that same config
        lines.append(
            f"{tex_escape(asset)} & (a) signe $r_{{t+1}}$ & "
            f"{100*best['dir_accuracy']:.1f}\\,\\% & {100*best['dir_baseline']:.1f}\\,\\% & "
            f"{int(best['dir_n'])} & imprévisible (fait stylisé) \\\\"
        )
        lines.append(
            f"{tex_escape(asset)} & (b) régime de vol. $t{{+}}1$ & "
            f"{100*best['vol_accuracy']:.1f}\\,\\% & {100*best['vol_baseline']:.1f}\\,\\% & "
            f"{int(best['vol_n'])} & prévisible (clustering) \\\\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Deux accuracy incomparables. (a) direction du rendement : $\sim$50\,\%. "
        r"(b) régime de volatilité Low/High prévu via $\alpha_t A$ (sans anticipation).}",
        r"\label{tab:acc_diagnose}", r"\end{table}", "",
    ]
    (tables / "acc_diagnose.tex").write_text("\n".join(lines), encoding="utf-8")

    # Simulation contrast
    leg = sim[sim["dgp"] == "legacy_3state"]["viterbi_acc"]
    ham = sim[sim["dgp"] == "hamilton_2state"]["viterbi_acc"]
    macros = Path("report/tables/macros.tex")
    extra = [
        f"\\newcommand{{\\accDirBtc}}{{{100*wf.loc[wf.asset.str.contains('BTC'), 'dir_accuracy'].mean():.1f}\\,\\%}}",
        f"\\newcommand{{\\accVolBtc}}{{{100*wf.loc[wf.asset.str.contains('BTC'), 'vol_accuracy'].max():.1f}\\,\\%}}",
        f"\\newcommand{{\\accDirEth}}{{{100*wf.loc[wf.asset.str.contains('ETH'), 'dir_accuracy'].mean():.1f}\\,\\%}}",
        f"\\newcommand{{\\accVolEth}}{{{100*wf.loc[wf.asset.str.contains('ETH'), 'vol_accuracy'].max():.1f}\\,\\%}}",
        f"\\newcommand{{\\simLegacyAcc}}{{{100*leg.mean():.1f}\\,\\%}}",
        f"\\newcommand{{\\simHamiltonAcc}}{{{100*ham.mean():.1f}\\,\\%}}",
        f"\\newcommand{{\\simHamiltonMax}}{{{100*ham.max():.1f}\\,\\%}}",
    ]
    drop_prefixes = (
        "\\newcommand{\\accDir", "\\newcommand{\\accVol",
        "\\newcommand{\\simLegacy", "\\newcommand{\\simHamilton",
    )
    if macros.exists():
        kept = [ln for ln in macros.read_text(encoding="utf-8").splitlines()
                if not ln.startswith(drop_prefixes)]
        macros.write_text("\n".join(kept + extra) + "\n", encoding="utf-8")
    else:
        macros.write_text("\n".join(extra) + "\n", encoding="utf-8")

    # overlap diagnostic
    ov_legacy = regime_overlap_summary(RegimeSpec())
    ov_ham = regime_overlap_summary(HamiltonSpec())
    ov_legacy.to_csv(out / "overlap_legacy.csv", index=False)
    ov_ham.to_csv(out / "overlap_hamilton.csv", index=False)


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    # ---- Simulations first (fast feedback on the >85 % claim)
    log.info("=== Simulations (legacy vs Hamilton) ===")
    sim = run_simulations(args)
    sim.to_csv(args.out / "simulation_recovery.csv", index=False)
    log.info("Legacy 3-state mean Viterbi: %.1f%% (majority baseline ~%.1f%%)",
             100 * sim.loc[sim.dgp == "legacy_3state", "viterbi_acc"].mean(),
             100 * sim.loc[sim.dgp == "legacy_3state", "majority_baseline"].mean())
    log.info("Hamilton 2-state mean Viterbi: %.1f%% (max %.1f%%)",
             100 * sim.loc[sim.dgp == "hamilton_2state", "viterbi_acc"].mean(),
             100 * sim.loc[sim.dgp == "hamilton_2state", "viterbi_acc"].max())

    # ---- Real assets
    all_wf = []
    gauss = {}
    pseudo_rows = []
    for asset in args.assets:
        path = args.data_dir / f"{asset}_1d.csv"
        if not path.exists():
            # try yahoo cache naming from collecte_donnees
            alts = list(args.data_dir.glob(f"{asset}*.csv"))
            if not alts:
                raise SystemExit(f"Missing {path}. Run: python collecte_donnees.py")
            path = alts[0]
        df = load_csv(path)
        log.info("=== %s (%s) ===", asset, path.name)
        res = run_asset(asset, df, args)
        res["walk_forward"].to_csv(args.out / f"walk_forward_{asset}.csv", index=False)
        res["gaussianity"].to_csv(args.out / f"feature_gaussianity_{asset}.csv")
        all_wf.append(res["walk_forward"])
        gauss[asset] = res["gaussianity"]

        feats = build_features(df).dropna()
        for fs_name, cols in {
            "log_ret+log_vol_20": ("log_ret", "log_vol_20"),
            "log_ret+log_park_1d": ("log_ret", "log_park_vol_1d"),
        }.items():
            pr = in_sample_pseudo_residual_compare(feats, cols, args.seed)
            pr.insert(0, "asset", asset)
            pr.insert(1, "features", fs_name)
            pseudo_rows.append(pr)

    wf = pd.concat(all_wf, ignore_index=True)
    wf.to_csv(args.out / "walk_forward_all.csv", index=False)
    pseudo = pd.concat(pseudo_rows, ignore_index=True)
    pseudo.to_csv(args.out / "pseudo_residuals_compare.csv", index=False)

    plot_summary(wf, sim, args.out)
    write_latex(wf, sim, gauss, args.out)

    # ---- Console verdict
    print("\n" + "=" * 72)
    print("VERDICT — three accuracies, not one")
    print("=" * 72)
    print("\n(a) Next-day RETURN DIRECTION (real crypto):")
    print(wf.groupby("asset")[["dir_accuracy", "dir_baseline"]].mean().to_string(
        float_format=lambda x: f"{100*x:.1f}%"))
    print("  → naturally ~50 %. An 80 % target here is not a realistic HMM goal.")

    print("\n(b) Next-day VOLATILITY REGIME via α_t·A (real crypto, best per asset):")
    for asset, sub in wf.groupby("asset"):
        best = sub.loc[sub["vol_accuracy"].idxmax()]
        print(f"  {asset}: {100*best.vol_accuracy:.1f}%  "
              f"(baseline {100*best.vol_baseline:.1f}%, "
              f"K={int(best.K)} {best.emission}, features={best.features})")

    print("\n(c) Simulated state recovery (Viterbi + label matching):")
    print(f"  Legacy 3-state (overlapping):  {100*sim.loc[sim.dgp=='legacy_3state','viterbi_acc'].mean():.1f}%")
    print(f"  Hamilton 2-state (separated):  {100*sim.loc[sim.dgp=='hamilton_2state','viterbi_acc'].mean():.1f}%  "
          f"(max {100*sim.loc[sim.dgp=='hamilton_2state','viterbi_acc'].max():.1f}%)")
    print(f"\nOutputs → {args.out.resolve()}")


if __name__ == "__main__":
    main()
