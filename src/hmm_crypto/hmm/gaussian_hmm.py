"""Estimation du GaussianHMM, sélection du nombre d'états et lecture des régimes.

Reprend la démarche des cellules 63, 66 et 72 du notebook :

- plusieurs initialisations EM (graines), covariance pleine ;
- un ajustement n'est retenu que s'il a **réellement convergé** : gain final de
  log-vraisemblance dans [-1e-6, tol[ et nombre d'itérations < n_iter ;
- parmi les ajustements retenus, la meilleure log-vraisemblance d'apprentissage.

Ajouts :

- **ordre canonique des états** (par rendement moyen croissant) : sans cela,
  l'« état 3 » d'un entraînement n'est pas l'« état 3 » du suivant (*label switching*) ;
- **log-score de validation prédictif**, calculé en filtrant la validation à la
  suite de l'apprentissage (continuité de la chaîne, comme la cellule 73).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

from hmm_crypto.hmm.inference import (
    ForwardResult,
    expected_durations,
    forward_filter,
    gaussian_log_emissions,
    safe_log,
    stationary_distribution,
)

FloatArray = NDArray[np.float64]

_MIN_GAIN = -1e-6  # tolérance de la cellule 63 sur une légère baisse numérique


class NoConvergedModelError(RuntimeError):
    """Aucune initialisation n'a produit un ajustement convergé."""


@dataclass(frozen=True)
class FitResult:
    model: Any  # GaussianHMM (hmmlearn n'est pas typé)
    n_states: int
    seed: int
    log_likelihood: float
    aic: float
    bic: float
    n_iter: int
    n_converged_seeds: int


def _converged(model: Any, n_iter: int, tol: float) -> bool:
    history = list(model.monitor_.history)
    if len(history) < 2:
        return False
    gain = history[-1] - history[-2]
    return bool(np.isfinite(gain) and _MIN_GAIN <= gain < tol and model.monitor_.iter < n_iter)


def reorder_states(model: Any, order: Sequence[int] | NDArray[np.int64]) -> Any:
    """Permute les états d'un GaussianHMM ajusté (π, A, moyennes, covariances)."""
    perm = np.asarray(order, dtype=np.int64)
    if sorted(perm.tolist()) != list(range(model.n_components)):
        raise ValueError("order doit être une permutation des états")
    model.startprob_ = model.startprob_[perm]
    model.transmat_ = model.transmat_[np.ix_(perm, perm)]
    model.means_ = model.means_[perm]
    if model.covariance_type != "tied":  # "tied" : covariance commune, rien à permuter
        # On permute le stockage interne tel quel : sa forme dépend du type de
        # covariance (et, en « spherical », de la version de hmmlearn), donc le
        # reconstruire depuis la propriété ``covars_`` serait fragile.
        model._covars_ = np.asarray(model._covars_)[perm].copy()
    return model


def canonical_order(model: Any, return_index: int = 0) -> Any:
    """Trie les états par rendement moyen croissant (état 0 = le plus baissier)."""
    return reorder_states(model, np.argsort(model.means_[:, return_index], kind="stable"))


def fit_gaussian_hmm(
    x: FloatArray,
    n_states: int,
    seeds: Sequence[int],
    covariance_type: str = "full",
    n_iter: int = 800,
    tol: float = 1e-4,
    min_covar: float = 1e-3,
) -> FitResult:
    """Ajuste un GaussianHMM avec plusieurs initialisations et garde le meilleur convergé."""
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("x doit être une matrice 2D sans NaN ni infini")
    best: Any = None
    best_ll = -np.inf
    best_seed = -1
    n_ok = 0
    for seed in seeds:
        model = GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=n_iter,
            tol=tol,
            min_covar=min_covar,
            random_state=seed,
            implementation="scaling",
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(x)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
        if not _converged(model, n_iter, tol):
            continue
        ll = float(model.score(x))
        if not np.isfinite(ll):
            continue
        n_ok += 1
        if ll > best_ll:
            best, best_ll, best_seed = model, ll, seed

    if best is None:
        raise NoConvergedModelError(f"{n_states} états : aucune initialisation convergée")
    best = canonical_order(best)
    return FitResult(
        model=best,
        n_states=n_states,
        seed=best_seed,
        log_likelihood=best_ll,
        aic=float(best.aic(x)),
        bic=float(best.bic(x)),
        n_iter=int(best.monitor_.iter),
        n_converged_seeds=n_ok,
    )


def model_log_params(model: Any) -> tuple[FloatArray, FloatArray]:
    """(ln π, ln A) d'un modèle ajusté."""
    return safe_log(model.startprob_), safe_log(model.transmat_)


def filter_states(model: Any, x: FloatArray) -> ForwardResult:
    """Probabilités filtrées P(S_t | x_0..x_t) : sans aucune information future."""
    log_pi, log_a = model_log_params(model)
    log_b = gaussian_log_emissions(x, model.means_, model.covars_)
    return forward_filter(log_pi, log_a, log_b)


def predictive_log_score(model: Any, x_history: FloatArray, x_new: FloatArray) -> float:
    """Log-score prédictif moyen par jour sur ``x_new``, la chaîne ayant filtré ``x_history``.

    Égal à ``(ln p(history, new) - ln p(history)) / len(new)`` : chaque jour est
    évalué avec la seule information des jours précédents.
    """
    full = filter_states(model, np.vstack([x_history, x_new]))
    return float(full.log_scales[len(x_history) :].mean())


def select_n_states(
    x_fit: FloatArray,
    x_val: FloatArray,
    grid: Sequence[int],
    seeds: Sequence[int],
    **fit_kwargs: Any,
) -> tuple[pd.DataFrame, dict[int, FitResult]]:
    """Compare les nombres d'états : AIC/BIC (apprentissage) et log-score de validation."""
    rows: list[dict[str, Any]] = []
    fits: dict[int, FitResult] = {}
    for n in grid:
        try:
            fit = fit_gaussian_hmm(x_fit, n, seeds, **fit_kwargs)
        except NoConvergedModelError:
            rows.append({"n_states": n, "converged": False})
            continue
        fits[n] = fit
        filtered_fit = filter_states(fit.model, x_fit)
        rows.append(
            {
                "n_states": n,
                "converged": True,
                "seed": fit.seed,
                "n_converged_seeds": fit.n_converged_seeds,
                "log_likelihood_fit": fit.log_likelihood,
                "aic_fit": fit.aic,
                "bic_fit": fit.bic,
                "val_log_score_per_day": predictive_log_score(fit.model, x_fit, x_val),
                "min_occupation_pct": 100 * filtered_fit.filtered.mean(axis=0).min(),
            }
        )
    return pd.DataFrame(rows).set_index("n_states"), fits


def regime_table(
    model: Any,
    scaler: StandardScaler,
    feature_names: Sequence[str],
    return_feature: str = "Rendement",
) -> pd.DataFrame:
    """Description des régimes en unités d'origine.

    Pour chaque état : moyennes des variables, volatilité du rendement, persistance
    a_ii, durée moyenne 1/(1 - a_ii) (chapitre 3 : temps de séjour géométrique) et
    poids dans la loi stationnaire de la chaîne.
    """
    idx = list(feature_names).index(return_feature)
    means = scaler.inverse_transform(model.means_)
    return_vol = np.sqrt(model.covars_[:, idx, idx]) * scaler.scale_[idx]
    table = pd.DataFrame(means, columns=list(feature_names))
    table.insert(0, "volatilite_rendement", return_vol)
    table["persistance"] = np.diag(model.transmat_)
    table["duree_moyenne_jours"] = expected_durations(model.transmat_)
    table["poids_stationnaire"] = stationary_distribution(model.transmat_)
    table.index.name = "etat"
    return table
