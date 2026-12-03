"""Phase 3 : consolide les résultats (BTC, ETH, simulation) en tableaux LaTeX et figures.

Ce script NE recalcule PAS les modèles : il lit les sorties de `scripts/run_pipeline.py`
(results/<nom>/...) et de `scripts/verifier_gaussianite.py` (results/gaussianite/...), puis :
  * génère des tableaux LaTeX dans report/tables/  (chiffres jamais saisis à la main) ;
  * copie les figures utiles dans report/figures/ ;
  * ajoute deux analyses de Phase 3 absentes du pipeline :
      - sensibilité aux frais de transaction (0 / 10 / 25 / 50 pdb) ;
      - test par bootstrap par blocs : l'écart de Sharpe stratégie - Buy & Hold est-il
        distinguable de zéro ? (IC à 95 %).

Utilisation (après les runs) :
    python scripts/run_pipeline.py --source csv --csv data/raw/BTC-USD_1d.csv --name BTC-USD
    python scripts/run_pipeline.py --source csv --csv data/raw/ETH-USD_1d.csv --name ETH-USD
    python scripts/run_pipeline.py --source sim --name simulation
    python scripts/verifier_gaussianite.py
    python scripts/make_report_assets.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from hmm_crypto.backtest import performance_metrics

ASSETS = ["BTC-USD", "ETH-USD"]
STRATS = {"expected_return": "HMM directionnelle", "mean_variance": "HMM moyenne-variance"}
COSTS_BPS = (0, 10, 25, 50)
FIGURES = ["equity_curve.png", "regimes_viterbi.png", "regimes_filtered_oos.png",
           "transition_matrix.png", "model_selection.png", "em_convergence.png"]


# --------------------------------------------------------------------------- #
# Mini-générateur de tableaux LaTeX (évite la dépendance à jinja2 de pandas >= 2)
# --------------------------------------------------------------------------- #
def tex_escape(s: str) -> str:
    s = str(s)
    if "$" in s:  # cellule contenant du mode math déjà écrit en LaTeX : ne pas toucher
        return s
    return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#"))


def tex_table(df: pd.DataFrame, caption: str, label: str, index_name: str = "") -> str:
    """df : valeurs déjà formatées en texte. Retourne un environnement table (booktabs)."""
    cols = "l" + "r" * df.shape[1]
    wide = df.shape[1] >= 5  # tableau large : police réduite et colonnes resserrées pour tenir en page
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\footnotesize\setlength{\tabcolsep}{4pt}" if wide else r"\small",
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join([tex_escape(index_name)] + [tex_escape(c) for c in df.columns]) + r" \\",
             r"\midrule"]
    for idx, row in df.iterrows():
        lines.append(" & ".join([tex_escape(idx)] + [str(v) for v in row.to_numpy()]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}", ""]
    return "\n".join(lines)


def pct(x: float, d: int = 1) -> str:
    return "--" if pd.isna(x) else rf"{100 * x:.{d}f}\,\%"


def num(x: float, d: int = 2) -> str:
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def sci(p: float) -> str:
    """p-value en notation compacte lisible."""
    if pd.isna(p):
        return "--"
    if p < 1e-300:
        return r"$<10^{-300}$"
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return rf"$<10^{{{e + 1}}}$"
    return f"{p:.3f}"


# --------------------------------------------------------------------------- #
# Analyses de Phase 3 ajoutées
# --------------------------------------------------------------------------- #
def returns_with_cost(bt: pd.DataFrame, cost_bps: float) -> pd.Series:
    """Rendement de la stratégie pour un autre niveau de frais (mêmes positions)."""
    cost = (cost_bps / 1e4) * bt["turnover"].shift(1).fillna(0.0)
    return bt["position"] * bt["asset_ret"] - cost


def block_bootstrap_sharpe_diff(a: np.ndarray, b: np.ndarray, block: int = 20,
                                n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """IC à 95 % de Sharpe(a) - Sharpe(b) par bootstrap par blocs (conserve l'autocorrélation).

    Tire les MÊMES blocs de dates pour a et b (comparaison appariée).
    Retourne (écart observé, borne basse, borne haute), Sharpe annualisé sur 365 jours.
    """
    rng = np.random.default_rng(seed)
    T = len(a)
    n_blocks = int(np.ceil(T / block))

    def sharpe(x):  # x : (n_boot, T)
        return x.mean(axis=1) / x.std(axis=1, ddof=1) * np.sqrt(365)

    starts = rng.integers(0, T - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :T]
    diffs = sharpe(a[idx]) - sharpe(b[idx])
    obs = (a.mean() / a.std(ddof=1) - b.mean() / b.std(ddof=1)) * np.sqrt(365)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--report", type=Path, default=Path("report"))
    args = ap.parse_args()
    tdir, fdir = args.report / "tables", args.report / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    macros: dict[str, str] = {}
    summary: dict = {}

    # ---------------- Performance, régimes, frais, bootstrap : par actif ---------------- #
    for a in ASSETS:
        d = args.results / a
        if not d.exists():
            raise SystemExit(f"Résultats absents : {d}. Lancer scripts/run_pipeline.py pour {a}.")
        key = a.split("-")[0].lower()
        perf = pd.read_csv(d / "performance.csv", index_col=0)
        reg = pd.read_csv(d / "regime_statistics.csv", index_col=0)
        cfg = json.loads((d / "run_config.json").read_text())

        # -- Table performance hors-échantillon (walk-forward)
        rows = {"CAGR": ("cagr", pct), "Volatilité annualisée": ("ann_vol", pct),
                "Ratio de Sharpe": ("sharpe", num), "Ratio de Sortino": ("sortino", num),
                "Drawdown maximum": ("max_drawdown", pct), "Calmar": ("calmar", num),
                "Exposition moyenne": ("avg_exposure", pct), "Rotation annuelle": ("ann_turnover", num)}
        t = pd.DataFrame({c: [f(perf.loc[m, c]) for m, f in rows.values()] for c in perf.columns},
                         index=list(rows))
        (tdir / f"perf_{key}.tex").write_text(tex_table(
            t, f"{a} : performance hors-échantillon (walk-forward, frais {cfg['cost_bps']:g} pdb).",
            f"tab:perf_{key}", "Métrique"), encoding="utf-8")

        # -- Table des régimes (ex-post, échantillon complet)
        r = pd.DataFrame({
            "Rendement annualisé": [pct(v, 0) for v in reg["ann_return"]],
            "Volatilité annualisée": [pct(v, 0) for v in reg["ann_vol"]],
            "Fréquence": [pct(v, 0) for v in reg["frequency"]],
            "Durée moyenne (j)": [num(v, 0) for v in reg["expected_duration_days"]],
        }, index=reg.index)
        (tdir / f"regimes_{key}.tex").write_text(tex_table(
            r, f"{a} : caractéristiques des régimes (ex-post, K = {cfg['K']}).",
            f"tab:regimes_{key}", "Régime"), encoding="utf-8")

        # -- Sensibilité aux frais + bootstrap (à partir des backtests sauvegardés)
        bts = {n: pd.read_csv(d / f"backtest_{m}.csv", index_col=0, parse_dates=True)
               for m, n in STRATS.items()}
        for n, bt in bts.items():  # contrôle : on retrouve bien les rendements sauvegardés
            ref = returns_with_cost(bt, cfg["cost_bps"])
            assert np.allclose(ref, bt["strategy_ret"], atol=1e-10), "incohérence du calcul des frais"
        bh = next(iter(bts.values()))["buyhold_ret"]
        sens = {}
        for n, bt in bts.items():
            sens[n] = [num(performance_metrics(returns_with_cost(bt, c))["sharpe"]) for c in COSTS_BPS]
        sens["Buy & Hold"] = [num(performance_metrics(bh)["sharpe"])] * len(COSTS_BPS)
        s = pd.DataFrame(sens, index=[f"{c} pdb" for c in COSTS_BPS])
        (tdir / f"couts_{key}.tex").write_text(tex_table(
            s, f"{a} : ratio de Sharpe selon les frais de transaction.", f"tab:couts_{key}",
            "Frais"), encoding="utf-8")

        boot_rows = {}
        for n, bt in bts.items():
            obs, lo, hi = block_bootstrap_sharpe_diff(bt["strategy_ret"].to_numpy(), bh.to_numpy())
            boot_rows[n] = [num(obs), f"[{lo:.2f} ; {hi:.2f}]",
                            "oui" if (lo > 0 or hi < 0) else "non"]
            summary[f"{a}|{n}|sharpe_diff"] = {"obs": obs, "ci95": [lo, hi]}
        # Libellés en texte brut : tex_table se charge de l'échappement LaTeX (& et %)
        bt_df = pd.DataFrame(boot_rows, index=["Écart de Sharpe (strat. - B&H)", "IC à 95 %",
                                               "Significatif ?"]).T
        txt = tex_table(bt_df, f"{a} : écart de Sharpe vs Buy \\& Hold (bootstrap par blocs de 20 jours, "
                               "2000 tirages).", f"tab:boot_{key}", "Stratégie")
        (tdir / f"boot_{key}.tex").write_text(txt, encoding="utf-8")

        # -- Macros LaTeX : quelques chiffres clés citables dans le texte
        for col, tag in [("HMM directionnelle", "Dir"), ("HMM moyenne-variance", "MV"),
                         ("Buy & Hold", "BH")]:
            macros[f"{key}Sharpe{tag}"] = num(perf.loc["sharpe", col])
            macros[f"{key}CAGR{tag}"] = pct(perf.loc["cagr", col], 0)
            macros[f"{key}MDD{tag}"] = pct(perf.loc["max_drawdown", col], 0)
            macros[f"{key}Vol{tag}"] = pct(perf.loc["ann_vol", col], 0)
        macros[f"{key}NDays"] = str(len(bh))
        macros[f"{key}Start"] = bh.index[0].strftime("%d/%m/%Y")
        macros[f"{key}End"] = bh.index[-1].strftime("%d/%m/%Y")
        summary[a] = {"perf": perf.to_dict(), "regimes": reg.to_dict(), "K": cfg["K"]}

        # -- Sélection du nombre d'états (sur la 1re fenêtre d'apprentissage)
        sel = pd.read_csv(d / "model_selection.csv", index_col=0)
        st = pd.DataFrame({"Log-vraisemblance": [num(v, 0) for v in sel["log_likelihood"]],
                           "BIC": [num(v, 0) for v in sel["bic"]],
                           "AIC": [num(v, 0) for v in sel["aic"]],
                           "Val. hors-éch. / jour": [num(v, 3) for v in sel["val_ll_per_obs"]]},
                          index=[f"K = {k}" for k in sel.index])
        (tdir / f"selection_{key}.tex").write_text(tex_table(
            st, f"{a} : sélection du nombre d'états (première fenêtre de 730 jours).",
            f"tab:selection_{key}", "Modèle"), encoding="utf-8")
        macros[f"{key}KBic"] = str(int(sel["bic"].idxmin()))
        macros[f"{key}KCv"] = str(int(sel["val_ll_per_obs"].idxmax()))

        for f in FIGURES:  # figures par actif
            if (d / f).exists():
                shutil.copy(d / f, fdir / f"{key}_{f}")

    # ---------------- Simulation (vérité terrain connue) ---------------- #
    sim = args.results / "simulation"
    if sim.exists():
        cfg = json.loads((sim / "run_config.json").read_text())
        macros["simAcc"] = pct(cfg.get("viterbi_accuracy_vs_truth", float("nan")), 0)
        # Référence : part du régime majoritaire dans la trajectoire simulée (même graine/longueur
        # que run_pipeline.py). Un classifieur « toujours haussier » atteindrait ce score.
        from hmm_crypto.simulate import simulate_market
        _, truth = simulate_market(2500, random_state=cfg.get("seed", 0))
        shares = truth.value_counts(normalize=True).sort_index()
        macros["simBase"] = pct(float(shares.max()), 0)
        macros["simShareBull"] = pct(float(shares.get(0, 0.0)), 0)
        macros["simSharePanic"] = pct(float(shares.get(2, 0.0)), 0)
        reg = pd.read_csv(sim / "regime_statistics.csv", index_col=0)
        r = pd.DataFrame({"Rendement annualisé": [pct(v, 0) for v in reg["ann_return"]],
                          "Volatilité annualisée": [pct(v, 0) for v in reg["ann_vol"]],
                          "Fréquence": [pct(v, 0) for v in reg["frequency"]],
                          "Durée moyenne (j)": [num(v, 0) for v in reg["expected_duration_days"]]},
                         index=reg.index)
        (tdir / "regimes_sim.tex").write_text(tex_table(
            r, "Marché simulé : régimes retrouvés par le HMM (vérité : haussier +0,30 \\%/j $\\sigma$ 2,5 \\% ; "
               "baissier $-0{,}25$ \\%/j $\\sigma$ 3,5 \\% ; panique $-1$ \\%/j $\\sigma$ 7 \\%).",
            "tab:regimes_sim", "Régime"), encoding="utf-8")
        perf = pd.read_csv(sim / "performance.csv", index_col=0)
        macros["simSharpeDir"] = num(perf.loc["sharpe", "HMM directionnelle"])
        macros["simSharpeBH"] = num(perf.loc["sharpe", "Buy & Hold"])
        for f in ("equity_curve.png", "regimes_viterbi.png"):
            if (sim / f).exists():
                shutil.copy(sim / f, fdir / f"sim_{f}")

    # ---------------- Gaussianité (script verifier_gaussianite.py) ---------------- #
    g = args.results / "gaussianite"
    if (g / "tests_normalite_marginale.csv").exists():
        m = pd.read_csv(g / "tests_normalite_marginale.csv", index_col=0)
        t = pd.DataFrame({"Skewness": [num(v) for v in m["skewness"]],
                          "Kurtosis (excès)": [num(v, 1) for v in m["excess_kurtosis"]],
                          "Shapiro $p$": [sci(v) for v in m["shapiro_p"]],
                          "Jarque-Bera $p$": [sci(v) for v in m["jarque_bera_p"]],
                          "$>3\\sigma$": [num(v) + r"\,\%" for v in m["pct_beyond_3sigma"]],
                          "Student $\\nu$": [num(v, 1) if v < 100 else r"$\infty$" for v in m["student_df"]]},
                         index=[i.replace("|", "--") for i in m.index])
        (tdir / "gauss_marginale.tex").write_text(tex_table(
            t, "Tests de normalité des features du HMM (apprentissage 2018--2024).", "tab:gauss_marg",
            "Série"), encoding="utf-8")
        p = pd.read_csv(g / "tests_pseudo_residus_hmm.csv", index_col=0)
        out = {}
        for asset in ("BTC", "ETH"):
            sub = p[p.index.str.startswith(asset)]
            out[f"{asset} : kurtosis"] = [num(v, 1) for v in sub["excess_kurtosis"]]
            out[f"{asset} : $|z|_{{max}}$"] = [num(v, 1) for v in sub["max_abs_z"]]
        ks = [i.split("K=")[1] for i in p.index[p.index.str.startswith("BTC")]]
        tt = pd.DataFrame(out, index=[f"K = {k}" for k in ks])
        (tdir / "gauss_pseudo.tex").write_text(tex_table(
            tt, "Pseudo-résidus du HMM : kurtosis en excès et plus grand écart selon K "
                "(0 si le modèle gaussien est correct).", "tab:gauss_pseudo", "Modèle"), encoding="utf-8")
        for a in ("BTC", "ETH"):
            if (g / f"{a}_marginales.png").exists():
                shutil.copy(g / f"{a}_marginales.png", fdir / f"gauss_{a.lower()}_marginales.png")
        if (g / "pseudo_residus_qq.png").exists():
            shutil.copy(g / "pseudo_residus_qq.png", fdir / "gauss_pseudo_residus_qq.png")
        # Kurtosis résiduelle des pseudo-résidus pour K = 1, 3, 7 (macros pour rapport et soutenance)
        for asset in ("BTC", "ETH"):
            for k, word in ((1, "One"), (3, "Three"), (7, "Seven")):
                row = p.loc[f"{asset} | pseudo-résidus K={k}"]
                macros[f"{asset.lower()}PseudoK{word}"] = num(row["excess_kurtosis"], 1)
        for asset in ("BTC", "ETH"):
            mr = m.loc[f"{asset} | Rendement"]
            macros[f"{asset.lower()}Kurt"] = num(mr["excess_kurtosis"], 1)
            macros[f"{asset.lower()}Skew"] = num(mr["skewness"], 2)
            macros[f"{asset.lower()}Nu"] = num(mr["student_df"], 1)
            macros[f"{asset.lower()}ThreeSigma"] = num(mr["pct_beyond_3sigma"], 2)

    # ---------------- Fichier de macros ---------------- #
    lines = ["% Fichier GÉNÉRÉ par scripts/make_report_assets.py -- ne pas modifier à la main."]
    for k, v in macros.items():
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    (tdir / "macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.report / "phase3_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"OK : {len(list(tdir.glob('*.tex')))} fichiers LaTeX dans {tdir}, "
          f"{len(list(fdir.glob('*.png')))} figures dans {fdir}")


if __name__ == "__main__":
    main()
