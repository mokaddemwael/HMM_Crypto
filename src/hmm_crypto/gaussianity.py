"""Tests de normalité (loi gaussienne) des données injectées dans le HMM.

Pourquoi ce module ?
--------------------
Le HMM gaussien suppose que, *sachant le régime* s_t, l'observation suit une loi
normale :  x_t | s_t = k  ~  N(mu_k, Sigma_k).  Deux questions distinctes :

  1. Les features prises globalement (marginalement) sont-elles gaussiennes ?
     -> presque sûrement NON pour des cryptos (queues épaisses, asymétrie).
        Ce n'est pas bloquant : le HMM est un *mélange* de gaussiennes, qui peut
        reproduire des queues épaisses.
  2. Le HMM ajusté explique-t-il vraiment les données ? On le vérifie avec les
     *pseudo-résidus* (Zucchini & MacDonald, 2009) : si le modèle est correct, les
     pseudo-résidus de prévision à un pas  z_t = Phi^{-1}( F_t(x_t) )  suivent
     exactement N(0, 1), où F_t est la fonction de répartition prédictive du HMM.

Les tests statistiques utilisés
-------------------------------
* Shapiro-Wilk          : puissant sur petits/moyens échantillons (N < 5000).
* Jarque-Bera           : basé sur asymétrie (skewness) et kurtosis.
* D'Agostino K²         : combine un test d'asymétrie et un test de kurtosis.
* Lilliefors (KS)       : Kolmogorov-Smirnov avec paramètres ESTIMÉS. Le KS classique
                          avec mu et sigma estimés sur les données est biaisé
                          (trop conservateur) ; Lilliefors corrige ce biais.
* Anderson-Darling      : comme KS mais plus sensible aux queues.
Hypothèse nulle H0 de TOUS ces tests : « les données sont gaussiennes ».
p-value < 5 %  =>  on rejette la normalité.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
from statsmodels.stats.diagnostic import acorr_ljungbox, lilliefors

from .hmm import GaussianHMM

ALPHA = 0.05  # seuil de décision


# --------------------------------------------------------------------------- #
# 1. Features réellement injectées dans le HMM (mêmes définitions que le notebook)
# --------------------------------------------------------------------------- #
def hmm_input_features(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruit les features du HMM final du notebook CRISP-DM.

    `df` : OHLCV en minuscules (colonnes open, high, low, close, volume), indexé par date.

    Features (identiques à `notebooks/HMM_Crypto_CRISP_DM.ipynb`) :
      Rendement           100 * ln(C_t / C_{t-1})                (en %)
      Log_Amplitude       ln(1 + 100 * ln(H_t / L_t))            (étendue intrajournalière)
      Variation_LogVolume ln(1 + V_t) - ln(1 + V_{t-1})          (variation du volume)
      Log_Volatilite_30j  ln(1 + écart-type glissant 30 j du rendement)
    Et, pour le pipeline du package `hmm_crypto` (scripts/run_pipeline.py) :
      vol_20              écart-type glissant 20 j des rendements log (non annualisé)
    """
    out = pd.DataFrame(index=df.index)
    out["Rendement"] = 100.0 * np.log(df["close"]).diff()
    out["Log_Amplitude"] = np.log1p(100.0 * np.log(df["high"] / df["low"]))
    out["Variation_LogVolume"] = np.log1p(df["volume"]).diff()
    out["Log_Volatilite_30j"] = np.log1p(out["Rendement"].rolling(30, min_periods=30).std())
    out["vol_20"] = np.log(df["close"]).diff().rolling(20, min_periods=20).std()
    return out.replace([np.inf, -np.inf], np.nan).dropna()


# --------------------------------------------------------------------------- #
# 2. Batterie de tests de normalité sur une série 1-D
# --------------------------------------------------------------------------- #
@dataclass
class NormalityReport:
    """Résumé chiffré de la normalité d'une série."""

    name: str
    n: int
    skewness: float          # 0 pour une loi normale
    excess_kurtosis: float   # 0 pour une loi normale (Fisher) ; > 0 = queues épaisses
    shapiro_p: float
    jarque_bera_p: float
    dagostino_p: float
    lilliefors_p: float
    anderson_stat: float
    anderson_p: float
    pct_beyond_3sigma: float  # % d'observations à plus de 3 écarts-types (normale : 0,27 %)
    max_abs_z: float          # plus grand écart standardisé observé
    student_df: float         # degrés de liberté de la Student-t ajustée (petit = queues épaisses)
    aic_gap_t_vs_norm: float  # AIC(normale) - AIC(Student-t) : > 0 => Student-t décrit mieux
    ljungbox_sq_p: float      # p-value Ljung-Box (10 retards) sur x^2 : regroupement de volatilité

    @property
    def n_tests_rejecting(self) -> int:
        """Nombre de tests (sur 5) qui rejettent la normalité à 5 %."""
        flags = [
            self.shapiro_p < ALPHA,
            self.jarque_bera_p < ALPHA,
            self.dagostino_p < ALPHA,
            self.lilliefors_p < ALPHA,
            self.anderson_p < ALPHA,
        ]
        return int(sum(flags))

    @property
    def gaussian_rejected(self) -> bool:
        """Verdict global : normalité rejetée si au moins 4 tests sur 5 la rejettent."""
        return self.n_tests_rejecting >= 4

    def as_row(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()}
        d["tests_rejetant_normalite_sur_5"] = self.n_tests_rejecting
        d["normalite_rejetee"] = self.gaussian_rejected
        return d


def _anderson_darling(x: np.ndarray) -> tuple[float, float]:
    """Statistique et p-value d'Anderson-Darling (normalité), compatible SciPy ancien et récent.

    SciPy >= 1.17 impose de choisir `method` et fournit directement la p-value ; les versions
    plus anciennes ne donnent que des valeurs critiques, dont on déduit une p-value approchée.
    """
    try:
        res = stats.anderson(x, dist="norm", method="interpolate")
        return float(res.statistic), float(res.pvalue)
    except TypeError:  # SciPy < 1.17 : pas d'argument `method`
        res = stats.anderson(x, dist="norm")
        crit5 = float(res.critical_values[list(res.significance_level).index(5.0)])
        return float(res.statistic), (0.01 if res.statistic > crit5 else 0.5)


def check_normality(x: np.ndarray | pd.Series, name: str = "x") -> NormalityReport:
    """Applique Shapiro-Wilk, Jarque-Bera, D'Agostino, Lilliefors et Anderson-Darling."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        raise ValueError(f"{name}: trop peu d'observations ({n}) pour tester la normalité.")

    mu, sd = x.mean(), x.std(ddof=1)
    z = (x - mu) / sd

    # Shapiro-Wilk : la p-value scipy est fiable jusqu'à N ~ 5000 ; au-delà on sous-échantillonne
    # régulièrement (sans aléa) pour rester dans la zone de validité.
    xs = x if n <= 5000 else x[:: int(np.ceil(n / 5000))]
    shapiro_p = float(stats.shapiro(xs).pvalue)

    jb_p = float(stats.jarque_bera(x).pvalue)
    dag_p = float(stats.normaltest(x).pvalue)
    lill_p = float(lilliefors(x, dist="norm", pvalmethod="table")[1])
    ad_stat, ad_p = _anderson_darling(x)

    # Queues : proportion au-delà de 3 sigma (0,27 % attendu sous la loi normale)
    pct3 = float(100.0 * np.mean(np.abs(z) > 3.0))

    # Student-t ajustée par maximum de vraisemblance : un petit nu (<~ 10) = queues épaisses
    df_t, loc_t, scale_t = stats.t.fit(x)
    ll_t = np.sum(stats.t.logpdf(x, df_t, loc_t, scale_t))
    ll_n = np.sum(norm.logpdf(x, mu, x.std(ddof=0)))
    aic_t, aic_n = 2 * 3 - 2 * ll_t, 2 * 2 - 2 * ll_n

    # Autocorrélation des carrés : indicateur de regroupement de volatilité (volatility clustering)
    lb = acorr_ljungbox(x**2, lags=[10], return_df=True)["lb_pvalue"].iloc[0]

    return NormalityReport(
        name=name,
        n=n,
        skewness=float(stats.skew(x)),
        excess_kurtosis=float(stats.kurtosis(x)),  # Fisher : 0 pour une normale
        shapiro_p=shapiro_p,
        jarque_bera_p=jb_p,
        dagostino_p=dag_p,
        lilliefors_p=lill_p,
        anderson_stat=float(ad_stat),
        anderson_p=float(ad_p),
        pct_beyond_3sigma=pct3,
        max_abs_z=float(np.abs(z).max()),
        student_df=float(df_t),
        aic_gap_t_vs_norm=float(aic_n - aic_t),
        ljungbox_sq_p=float(lb),
    )


def reports_to_frame(reports: list[NormalityReport]) -> pd.DataFrame:
    return pd.DataFrame([r.as_row() for r in reports]).set_index("name")


# --------------------------------------------------------------------------- #
# 3. Pseudo-résidus du HMM : le HMM corrige-t-il la non-gaussianité ?
# --------------------------------------------------------------------------- #
def hmm_pseudo_residuals(model: GaussianHMM, X: np.ndarray, feature_idx: int = 0) -> np.ndarray:
    """Pseudo-résidus de prévision à un pas pour UNE composante de x_t.

    Pour chaque jour t on forme la loi prédictive de la composante j AVANT de la voir :
        P(s_t = k | x_{1:t-1}) = prior_t(k)            (alpha_{t-1} @ A ; pi pour t = 1)
        F_t(x) = sum_k prior_t(k) * Phi( (x - mu_kj) / sigma_kj )     (mélange de gaussiennes)
    puis  z_t = Phi^{-1}( F_t(x_tj) ).
    Si le HMM est bien spécifié, z_t ~ N(0, 1) i.i.d. : on peut donc leur appliquer les mêmes
    tests de normalité. Un rejet = le mélange gaussien n'explique PAS entièrement les données.

    Remarque : paramètres estimés sur les mêmes données (diagnostic en échantillon).
    """
    X = np.asarray(X, dtype=float)
    alpha = model.filter_proba(X)                       # P(s_t | x_1..t), causal
    prior = np.vstack([model.startprob_, alpha[:-1] @ model.transmat_])  # P(s_t | x_1..t-1)
    mu = model.means_[:, feature_idx]                   # moyenne de la composante j par régime
    sd = np.sqrt(model.covars_[:, feature_idx, feature_idx])  # écart-type par régime
    # loi marginale d'une composante d'une gaussienne multivariée = gaussienne univariée
    a = (X[:, [feature_idx]] - mu[None, :]) / sd[None, :]
    # Précision numérique dans les QUEUES : F(x) proche de 1 s'écrase à 1.0 en double précision
    # (1 - 1e-17 == 1), ce qui tronquerait les valeurs extrêmes à ~ +/-8 sigma et masquerait
    # justement les queues épaisses qu'on veut mesurer. On calcule donc séparément la queue
    # gauche P(X <= x) et la queue droite P(X >= x) (fonction de survie), toutes deux précises.
    p_left = (prior * norm.cdf(a)).sum(axis=1)          # P(X_t <= x_t)
    p_right = (prior * norm.cdf(-a)).sum(axis=1)        # P(X_t >= x_t)
    tiny = 1e-300
    z = np.where(
        p_left <= 0.5,
        norm.ppf(np.clip(p_left, tiny, None)),          # moitié gauche : z = Phi^{-1}(F)
        -norm.ppf(np.clip(p_right, tiny, None)),        # moitié droite : z = -Phi^{-1}(1 - F)
    )
    return z


def within_regime_samples(
    model: GaussianHMM, X: np.ndarray, values: np.ndarray, min_size: int = 40
) -> dict[int, np.ndarray]:
    """Valeurs de `values` regroupées par régime (chemin de Viterbi, usage ex-post).

    Les petits régimes (< min_size jours) sont ignorés : un test de normalité y serait peu fiable.
    """
    path = model.predict(X)
    out = {}
    for k in range(model.n_states):
        v = np.asarray(values)[path == k]
        if len(v) >= min_size:
            out[k] = v
    return out


# --------------------------------------------------------------------------- #
# 4. Conclusion rédigée automatiquement à partir des chiffres
# --------------------------------------------------------------------------- #
def verdict_text(r: NormalityReport) -> str:
    """Phrase de conclusion pour une série (chiffres réels, pas de texte figé)."""
    if r.gaussian_rejected:
        reasons = []
        if abs(r.skewness) > 0.5:
            sens = "négative (plus de grosses baisses que de grosses hausses)" if r.skewness < 0 \
                else "positive (queue à droite plus lourde)"
            reasons.append(f"asymétrie {sens}, skewness = {r.skewness:+.2f}")
        if r.excess_kurtosis > 1:
            reasons.append(
                f"queues épaisses : kurtosis en excès = {r.excess_kurtosis:.1f} "
                f"({r.pct_beyond_3sigma:.2f} % des jours à plus de 3σ contre 0,27 % attendu)"
            )
        if r.student_df < 15:
            reasons.append(f"une Student-t à ν = {r.student_df:.1f} ddl décrit mieux la série")
        if r.ljungbox_sq_p < ALPHA:
            reasons.append("regroupement de volatilité (autocorrélation des carrés)")
        mild = abs(r.skewness) < 0.5 and abs(r.excess_kurtosis) < 1.0
        if mild:
            # Avec N ~ 2500 observations, même un petit écart est « statistiquement significatif »
            reasons.insert(0, f"rejet statistique mais écart MODÉRÉ en pratique "
                              f"(skewness = {r.skewness:+.2f}, kurtosis en excès = {r.excess_kurtosis:.2f})")
        why = " ; ".join(reasons) if reasons else "écart global à la loi normale"
        return f"NORMALITÉ REJETÉE ({r.n_tests_rejecting}/5 tests) : {why}."
    return (f"Normalité non rejetée ({r.n_tests_rejecting}/5 tests rejettent) : "
            f"skewness = {r.skewness:+.2f}, kurtosis en excès = {r.excess_kurtosis:.2f}.")
