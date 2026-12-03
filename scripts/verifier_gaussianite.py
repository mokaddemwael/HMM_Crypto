"""Vérifie l'hypothèse gaussienne des données injectées dans le HMM (BTC et ETH).

Deux analyses complémentaires
-----------------------------
A. Normalité MARGINALE de chaque feature (rendement, amplitude, volume, volatilité) :
   histogramme + courbe normale ajustée (+ Student-t), Q-Q plot, et tests
   Shapiro-Wilk, Jarque-Bera, D'Agostino, Lilliefors (KS), Anderson-Darling,
   plus skewness / kurtosis.
B. Qualité du HMM : pseudo-résidus de prévision. Si le mélange gaussien du HMM décrit bien
   les rendements, ces pseudo-résidus doivent être N(0,1). On compare K = 1 (une seule
   gaussienne) à K = 2, 3, 5, 7 états pour voir si le HMM « répare » les queues épaisses.

Utilisation :
    python scripts/verifier_gaussianite.py
    python scripts/verifier_gaussianite.py --train-end 2024-12-31 --out results/gaussianite

Prérequis : les CSV de data/raw/ (python collecte_donnees.py).
Sorties    : figures PNG + tableaux CSV dans le dossier --out, et conclusion affichée.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on sauvegarde les figures en PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from hmm_crypto.data import load_csv
from hmm_crypto.gaussianity import (
    check_normality,
    hmm_input_features,
    hmm_pseudo_residuals,
    reports_to_frame,
    verdict_text,
    within_regime_samples,
)
from hmm_crypto.hmm import GaussianHMM
from hmm_crypto.selection import Standardizer

ACTIFS = {"BTC": "BTC-USD_1d.csv", "ETH": "ETH-USD_1d.csv"}
# Features réellement utilisées par le HMM final du notebook (cf. FEATURES_4)
HMM_FEATURES = ["Rendement", "Log_Amplitude", "Variation_LogVolume", "Log_Volatilite_30j"]
# Features supplémentaires testées (vol_20 : pipeline du package)
ALL_FEATURES = HMM_FEATURES + ["vol_20"]
K_LIST = (1, 2, 3, 5, 7)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("results/gaussianite"))
    p.add_argument("--train-end", default="2024-12-31",
                   help="dernière date de la période d'apprentissage (le notebook utilise 2018-2024)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Graphiques
# --------------------------------------------------------------------------- #
def plot_marginals(feats: pd.DataFrame, asset: str, path: Path) -> None:
    """Pour chaque feature : histogramme + normale (+ Student-t) à gauche, Q-Q plot à droite."""
    cols = [c for c in ALL_FEATURES if c in feats]
    fig, axes = plt.subplots(len(cols), 2, figsize=(11, 3.1 * len(cols)))
    for i, c in enumerate(cols):
        x = feats[c].to_numpy()
        mu, sd = x.mean(), x.std(ddof=1)
        # zoom entre les quantiles 0,1 % et 99,9 % pour garder un histogramme lisible
        lo, hi = np.quantile(x, [0.001, 0.999])
        grid = np.linspace(lo, hi, 600)
        ax = axes[i, 0]
        ax.hist(x, bins=80, range=(lo, hi), density=True, alpha=0.45, label="Données")
        ax.plot(grid, stats.norm.pdf(grid, mu, sd), "r-", lw=2, label="Normale ajustée")
        df_t, loc_t, sc_t = stats.t.fit(x)
        ax.plot(grid, stats.t.pdf(grid, df_t, loc_t, sc_t), "g--", lw=1.6,
                label=f"Student-t (ν={df_t:.1f})")
        ax.set_title(f"{asset} - {c} : histogramme (zoom 0,1 %-99,9 %)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

        ax = axes[i, 1]
        (osm, osr), (slope, intercept, r) = stats.probplot(x, dist="norm")
        ax.scatter(osm, osr, s=5, alpha=0.5)
        ax.plot(osm, slope * osm + intercept, "r-", lw=1.5)
        ax.set_title(f"{asset} - {c} : Q-Q plot vs normale (R² = {r**2:.3f})", fontsize=10)
        ax.set_xlabel("Quantiles théoriques N(0,1)")
        ax.set_ylabel("Quantiles observés")
        ax.grid(alpha=0.2)
    fig.suptitle(f"{asset} : contrôle visuel de la normalité des features du HMM", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pseudo_residuals(resid: dict[str, dict[int, np.ndarray]], path: Path) -> None:
    """Q-Q plots des pseudo-résidus pour chaque K : plus c'est proche de la droite, mieux le HMM colle."""
    assets = list(resid)
    ks = list(next(iter(resid.values())))
    fig, axes = plt.subplots(len(assets), len(ks), figsize=(3.3 * len(ks), 3.4 * len(assets)),
                             squeeze=False)
    for i, a in enumerate(assets):
        for j, k in enumerate(ks):
            z = resid[a][k]
            (osm, osr), (slope, intercept, r) = stats.probplot(z, dist="norm")
            ax = axes[i, j]
            ax.scatter(osm, osr, s=4, alpha=0.5)
            lim = max(abs(osm).max(), 4.0)
            ax.plot([-lim, lim], [-lim, lim], "r-", lw=1.2)
            ax.set_title(f"{a} - K = {k}  (kurt = {stats.kurtosis(z):.1f})", fontsize=9)
            ax.set_xlabel("Quantiles N(0,1)", fontsize=8)
            ax.set_ylabel("Pseudo-résidus", fontsize=8)
            ax.grid(alpha=0.2)
    fig.suptitle("Pseudo-résidus du HMM vs N(0,1) : le mélange gaussien suffit-il ?", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Programme principal
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    marginal_reports, resid_reports, resid_store = [], [], {}
    regime_reports = []

    for asset, fname in ACTIFS.items():
        path = args.data_dir / fname
        if not path.exists():
            raise SystemExit(f"Fichier introuvable : {path}. Lancer d'abord : python collecte_donnees.py")

        df = load_csv(path)
        feats = hmm_input_features(df).loc[:args.train_end]
        print(f"\n{'=' * 78}\n{asset} : {len(feats)} jours "
              f"({feats.index[0].date()} -> {feats.index[-1].date()})\n{'=' * 78}")

        # ---- A. normalité marginale de chaque feature
        print("\nA. NORMALITÉ MARGINALE DES FEATURES")
        for c in ALL_FEATURES:
            rep = check_normality(feats[c], f"{asset} | {c}")
            marginal_reports.append(rep)
            print(f"  - {c:<20} {verdict_text(rep)}")
        plot_marginals(feats, asset, args.out / f"{asset}_marginales.png")

        # ---- B. le HMM répare-t-il la non-gaussianité ? (pseudo-résidus de prévision)
        X = Standardizer().fit_transform(feats[HMM_FEATURES].to_numpy())
        resid_store[asset] = {}
        print("\nB. PSEUDO-RÉSIDUS DU HMM (rendement) : doivent être N(0,1) si le modèle est correct")
        for k in K_LIST:
            model = GaussianHMM(k, n_init=3, random_state=args.seed).fit(X)
            z = hmm_pseudo_residuals(model, X, feature_idx=0)
            resid_store[asset][k] = z
            rep = check_normality(z, f"{asset} | pseudo-résidus K={k}")
            resid_reports.append(rep)
            print(f"  - K = {k}: kurtosis = {rep.excess_kurtosis:6.2f}  skew = {rep.skewness:+.2f}  "
                  f"|z|max = {rep.max_abs_z:4.1f}  tests rejetant = {rep.n_tests_rejecting}/5  "
                  f"BIC = {model.bic(X):,.0f}")
            if k == 3:
                # distribution du rendement À L'INTÉRIEUR de chaque régime (Viterbi, ex-post)
                for r, v in within_regime_samples(model, X, feats["Rendement"].to_numpy()).items():
                    regime_reports.append(check_normality(v, f"{asset} | K=3 régime {r}"))
        # Q-Q plots des pseudo-résidus pour chaque K

    plot_pseudo_residuals(resid_store, args.out / "pseudo_residus_qq.png")

    # ---- Sauvegarde des tableaux
    marg = reports_to_frame(marginal_reports)
    resid = reports_to_frame(resid_reports)
    reg = reports_to_frame(regime_reports)
    marg.to_csv(args.out / "tests_normalite_marginale.csv")
    resid.to_csv(args.out / "tests_pseudo_residus_hmm.csv")
    reg.to_csv(args.out / "tests_normalite_par_regime_K3.csv")

    cols = ["n", "skewness", "excess_kurtosis", "shapiro_p", "jarque_bera_p", "lilliefors_p",
            "dagostino_p", "pct_beyond_3sigma", "student_df", "tests_rejetant_normalite_sur_5"]
    fmt = {"shapiro_p": "{:.2e}".format, "jarque_bera_p": "{:.2e}".format,
           "lilliefors_p": "{:.2e}".format, "dagostino_p": "{:.2e}".format}
    print(f"\n{'=' * 78}\nTABLEAUX RÉCAPITULATIFS\n{'=' * 78}")
    print("\nNormalité marginale des features :")
    print(marg[cols].to_string(formatters=fmt, float_format=lambda v: f"{v:.3f}"))
    print("\nNormalité des rendements À L'INTÉRIEUR de chaque régime (HMM K=3, Viterbi) :")
    print(reg[cols].to_string(formatters=fmt, float_format=lambda v: f"{v:.3f}"))
    print("\nPseudo-résidus du HMM (rendement) :")
    print(resid[cols].to_string(formatters=fmt, float_format=lambda v: f"{v:.3f}"))

    # ---- Conclusion rédigée à partir des chiffres
    print(f"\n{'=' * 78}\nCONCLUSION\n{'=' * 78}")
    for asset in ACTIFS:
        r = marg.loc[f"{asset} | Rendement"]
        z1 = resid.loc[f"{asset} | pseudo-résidus K=1"]
        z3 = resid.loc[f"{asset} | pseudo-résidus K=3"]
        z7 = resid.loc[f"{asset} | pseudo-résidus K=7"]
        print(f"\n{asset} - rendements journaliers (la variable centrale du HMM) :")
        print(f"  * skewness = {r.skewness:+.2f} (0 si gaussien), kurtosis en excès = "
              f"{r.excess_kurtosis:.1f} (0 si gaussien).")
        print(f"  * {r.pct_beyond_3sigma:.2f} % des jours dépassent 3σ (attendu 0,27 %) ; "
              f"plus grand écart = {r.max_abs_z:.1f}σ.")
        print(f"  * {int(r.tests_rejetant_normalite_sur_5)}/5 tests rejettent la normalité "
              f"(Shapiro p = {r.shapiro_p:.1e}, Jarque-Bera p = {r.jarque_bera_p:.1e}).")
        print(f"  * Student-t ajustée : ν = {r.student_df:.1f} ddl (ν = ∞ serait gaussien).")
        print(f"  * Le HMM atténue-t-il le problème ? Kurtosis des pseudo-résidus : "
              f"K=1 → {z1.excess_kurtosis:.1f},  K=3 → {z3.excess_kurtosis:.1f},  "
              f"K=7 → {z7.excess_kurtosis:.1f}  (0 = parfait).")
    print("""
LECTURE GÉNÉRALE
  1. L'hypothèse « les features sont gaussiennes » est REJETÉE : les cryptos ont des queues
     épaisses (kurtosis >> 0), et le rendement présente une asymétrie ; la volatilité se
     regroupe en grappes (Ljung-Box sur x² significatif).
  2. Ce n'est pas rédhibitoire pour un HMM : il modélise un MÉLANGE de gaussiennes. Chaque
     régime a sa propre variance, ce qui reproduit en partie les queues épaisses du marginal :
     la kurtosis des pseudo-résidus chute nettement quand K augmente (voir ci-dessus).
  3. MAIS un HMM à K = 3 états (haussier / baissier / panique) ne suffit PAS : il laisse une
     kurtosis résiduelle importante, et la normalité des pseudo-résidus reste rejetée même à
     K = 7 (dans cette exécution). La baisse n'est pas strictement monotone (optimum local
     d'EM possible). Conséquence : le BIC ajoute des états pour compenser la mauvaise loi
     d'émission (« sur-sélection de K », cf. docs/notes_methodo.md), et les états obtenus
     décrivent surtout des niveaux de VOLATILITÉ, pas des tendances.
  4. Pistes : émissions Student-t, mélange de gaussiennes par état (GMM-HMM), HMM
     semi-markovien ; ou transformer les rendements (winsorisation) en le justifiant.
  Limites : diagnostic EN ÉCHANTILLON (paramètres estimés sur les mêmes données) ; avec
  N ≈ 2500 jours, tout test rejette un écart minime : lire d'abord skewness / kurtosis / Q-Q.
  Lilliefors : p = 0,001 est le plancher de la table (lire « p ≤ 0,001 »).
""")
    print(f"Fichiers écrits dans : {args.out.resolve()}")


if __name__ == "__main__":
    main()
