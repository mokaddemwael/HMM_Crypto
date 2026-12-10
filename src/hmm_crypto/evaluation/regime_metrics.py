r"""Évaluation de la prédiction des régimes (objectif du sujet : « prédire la transition
d'un état à un autre à court terme », « estimer la probabilité du régime futur »).

Conventions (sans fuite) :

- ``filtered[t]`` = P(S_t | F_t), ``predicted[t]`` = P(S_t | F_{t-1}) ;
- **régime constaté** au jour t : argmax de ``filtered[t]`` (connu à la clôture de t) ;
- **régime prédit** pour le jour t : argmax de ``predicted[t]`` (connu la veille).

Toute prédiction est comparée à la **référence de persistance** « le régime de demain
est celui d'aujourd'hui » : avec des régimes persistants (a_ii ≈ 0,95), cette
référence atteint déjà une forte accuracy ; seul l'écart avec elle mesure l'apport
du modèle.

**Prédire une transition.** L'événement est C_t = {S_t ≠ S_{t-1}}. Sa probabilité
connue la veille est

.. math:: P(C_t \mid \mathcal F_{t-1}) = 1 - \sum_k P(S_{t-1}=k \mid \mathcal F_{t-1})\, a_{kk},

évaluée par l'AUC ROC, le score de Brier (comparé au taux de base) et, pour un
seuil fixé sur la validation, la précision et le rappel.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _check(filtered: FloatArray, mask: NDArray[np.bool_]) -> None:
    if filtered.ndim != 2 or len(mask) != len(filtered):
        raise ValueError("filtered (T, K) et mask (T,) attendus")


def aggregate_probabilities(probs: FloatArray, mapping: Sequence[int], n_groups: int) -> FloatArray:
    """Somme les probabilités des états d'un même groupe (états -> macro-régimes)."""
    out = np.zeros((probs.shape[0], n_groups))
    for state, group in enumerate(mapping):
        out[:, group] += probs[:, state]
    return out


def next_regime_accuracy(
    filtered: FloatArray, predicted: FloatArray, mask: NDArray[np.bool_]
) -> dict[str, float]:
    """Accuracy du régime du jour t prédit la veille, contre la persistance."""
    _check(filtered, mask)
    truth = filtered.argmax(axis=1)
    model = predicted.argmax(axis=1)
    persistence = np.r_[-1, truth[:-1]]
    m = mask.copy()
    m[0] = False  # pas de « veille » pour le tout premier jour
    labels = np.unique(truth[m])
    return {
        "n": float(m.sum()),
        "accuracy_modele": float((model[m] == truth[m]).mean()),
        "accuracy_persistance": float((persistence[m] == truth[m]).mean()),
        "accuracy_equilibree_modele": float(balanced_accuracy_score(truth[m], model[m])),
        "accuracy_equilibree_persistance": float(balanced_accuracy_score(truth[m], persistence[m])),
        "nb_regimes_observes": float(len(labels)),
    }


def _grouped(probs: FloatArray, mapping: Sequence[int] | None) -> FloatArray:
    if mapping is None:
        return probs
    return aggregate_probabilities(probs, mapping, max(mapping) + 1)


def horizon_accuracy(
    filtered: FloatArray,
    transmat: FloatArray,
    horizons: Sequence[int],
    mask: NDArray[np.bool_],
    mapping: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Régime à h jours prédit par P(S_t | F_t) A^h, contre « pas de changement ».

    ``mapping`` (optionnel) regroupe les états en macro-régimes.
    """
    _check(filtered, mask)
    truth = _grouped(filtered, mapping).argmax(axis=1)
    rows = []
    for h in horizons:
        if h < 1:
            raise ValueError("horizon >= 1 attendu")
        pred_h = _grouped(filtered @ np.linalg.matrix_power(transmat, h), mapping).argmax(axis=1)
        origin = np.flatnonzero(mask[:-h]) if h < len(mask) else np.array([], dtype=int)
        origin = origin[mask[origin + h]]  # cible aussi dans la période évaluée
        if len(origin) == 0:
            continue
        target = truth[origin + h]
        rows.append(
            {
                "horizon_jours": h,
                "n": len(origin),
                "accuracy_modele": float((pred_h[origin] == target).mean()),
                "accuracy_persistance": float((truth[origin] == target).mean()),
            }
        )
    return pd.DataFrame(rows).set_index("horizon_jours")


def transition_probability(
    filtered: FloatArray, transmat: FloatArray, mapping: Sequence[int] | None = None
) -> FloatArray:
    """p[t] = P(régime_t ≠ régime_{t-1} | F_{t-1}) ; p[0] = NaN (pas de veille).

    Avec ``mapping``, « rester » signifie rester dans le même groupe :
    P(rester | S_{t-1} = i) = Σ_{j ∈ g(i)} a_ij. ``transmat`` peut être une matrice
    fixe (K, K) ou une suite de matrices (T, K, K) où A_t régit le passage t-1 -> t.
    """
    k = filtered.shape[1]
    same = (
        np.eye(k, dtype=bool)
        if mapping is None
        else np.asarray(mapping)[:, None] == np.asarray(mapping)[None, :]
    )
    if transmat.ndim == 3:  # matrices A_t variables (LSTM-HMM) : A_t sert au passage t-1 -> t
        stay_given_state = (transmat * same[None]).sum(axis=2)  # (T, K)
        stay = (filtered[:-1] * stay_given_state[1:]).sum(axis=1)
    else:
        stay = filtered[:-1] @ (transmat * same).sum(axis=1)
    return np.asarray(np.r_[np.nan, 1.0 - stay], dtype=np.float64)


def transition_events(
    filtered: FloatArray, mapping: Sequence[int] | None = None
) -> NDArray[np.bool_]:
    """C[t] = régime constaté en t différent de celui de t-1 ; C[0] = False."""
    truth = _grouped(filtered, mapping).argmax(axis=1)
    return np.asarray(np.r_[False, truth[1:] != truth[:-1]], dtype=bool)


def best_threshold(score: FloatArray, events: NDArray[np.bool_]) -> float:
    """Seuil maximisant le F1 (à choisir sur la validation, jamais sur le test)."""
    ok = np.isfinite(score)
    score, events = score[ok], events[ok]
    candidates = np.unique(np.round(score, 3))
    best, best_f1 = 0.5, -1.0
    for thr in candidates:
        f1 = f1_score(events, score >= thr, zero_division=0)
        if f1 > best_f1:
            best, best_f1 = float(thr), float(f1)
    return best


def transition_metrics_from_score(
    score: FloatArray,
    events: NDArray[np.bool_],
    mask: NDArray[np.bool_],
    threshold: float = 0.5,
) -> dict[str, float]:
    """Qualité d'une probabilité de transition déjà calculée (connue la veille)."""
    m = mask.copy()
    m[0] = False
    y, s = events[m], score[m]
    base_rate = float(y.mean())
    brier = float(np.mean((s - y) ** 2))
    brier_ref = float(np.mean((base_rate - y) ** 2))
    alarms = s >= threshold
    return {
        "n": float(m.sum()),
        "taux_transitions": base_rate,
        "auc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan"),
        "brier": brier,
        "brier_taux_de_base": brier_ref,
        "brier_skill_score": 1 - brier / brier_ref if brier_ref > 0 else float("nan"),
        "seuil": threshold,
        "precision": float(precision_score(y, alarms, zero_division=0)),
        "rappel": float(recall_score(y, alarms, zero_division=0)),
        "f1": float(f1_score(y, alarms, zero_division=0)),
    }


def transition_metrics(
    filtered: FloatArray,
    transmat: FloatArray,
    mask: NDArray[np.bool_],
    threshold: float = 0.5,
    mapping: Sequence[int] | None = None,
) -> dict[str, float]:
    """Qualité de la probabilité de transition prédite la veille."""
    _check(filtered, mask)
    return transition_metrics_from_score(
        transition_probability(filtered, transmat, mapping),
        transition_events(filtered, mapping),
        mask,
        threshold,
    )


def confusion_table(
    filtered: FloatArray,
    predicted: FloatArray,
    mask: NDArray[np.bool_],
    names: Mapping[int, str] | None = None,
) -> pd.DataFrame:
    """Matrice de confusion régime constaté (lignes) / régime prédit la veille (colonnes)."""
    truth = filtered.argmax(axis=1)
    model = predicted.argmax(axis=1)
    m = mask.copy()
    m[0] = False
    k = filtered.shape[1]
    labels = list(range(k))
    mat = confusion_matrix(truth[m], model[m], labels=labels)
    idx = [names[i] if names else str(i) for i in labels]
    return pd.DataFrame(mat, index=pd.Index(idx, name="constate"), columns=idx)
