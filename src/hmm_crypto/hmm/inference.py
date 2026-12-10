r"""Inférence dans un HMM : Forward (filtrage), Backward (lissage) et Viterbi.

Implémentation indépendante de hmmlearn, en espace logarithmique (stable même
quand les vraisemblances sont de l'ordre de 1e-300). Notations :

- ``log_pi[i] = ln P(S_0 = i)`` ; ``log_a[i, j] = ln P(S_{t+1} = j | S_t = i)`` ;
- ``log_b[t, i] = ln p(x_t | S_t = i)`` (densités d'émission).

**Lien avec le cours (chapitre 2, espérance conditionnelle).** Avec
:math:`\mathcal F_t = \sigma(x_0, \dots, x_t)`, la sortie de :func:`forward_filter` est

.. math::

    \hat\alpha_t(i) = P(S_t = i \mid \mathcal F_t)
                    = \mathbb E[\mathbf 1_{S_t=i} \mid \mathcal F_t],

donc un processus **adapté** : utilisable pour décider à la date t. Le lissage
:math:`\gamma_t(i) = P(S_t = i \mid \mathcal F_T)` et Viterbi conditionnent par
:math:`\mathcal F_T` (toute la série, y compris le futur) : ils ne doivent servir
qu'à l'analyse a posteriori, jamais à un signal de trading.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ForwardResult:
    """Résultat du filtrage.

    - ``filtered[t]`` = P(S_t | x_0..x_t) : connu à la clôture du jour t ;
    - ``predicted[t]`` = P(S_t | x_0..x_{t-1}) : connu **avant** d'observer le jour t ;
    - ``log_likelihood`` = ln p(x_0..x_{T-1}) ;
    - ``log_scales[t]`` = ln p(x_t | x_0..x_{t-1}) : log-score prédictif du jour t.
    """

    filtered: FloatArray
    predicted: FloatArray
    log_likelihood: float
    log_scales: FloatArray


def _check_inputs(log_pi: FloatArray, log_a: FloatArray, log_b: FloatArray) -> int:
    if log_b.ndim != 2:
        raise ValueError("log_b doit être de forme (T, K)")
    k = int(log_b.shape[1])
    if log_pi.shape != (k,) or log_a.shape != (k, k):
        raise ValueError("Dimensions incohérentes entre log_pi, log_a et log_b")
    if log_b.shape[0] == 0:
        raise ValueError("Séquence d'observations vide")
    return k


def safe_log(p: FloatArray) -> FloatArray:
    """ln(p) avec ln(0) = -inf sans avertissement."""
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(p, dtype=np.float64))


def gaussian_log_emissions(x: FloatArray, means: FloatArray, covars: FloatArray) -> FloatArray:
    """Matrice ``log_b[t, i] = ln N(x_t ; mu_i, Sigma_i)`` pour des covariances pleines."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n_states = means.shape[0]
    out = np.empty((x.shape[0], n_states), dtype=np.float64)
    for i in range(n_states):
        out[:, i] = multivariate_normal.logpdf(
            x, mean=means[i], cov=covars[i], allow_singular=False
        )
    return out


def forward_filter(log_pi: FloatArray, log_a: FloatArray, log_b: FloatArray) -> ForwardResult:
    """Algorithme Forward normalisé : probabilités filtrées et vraisemblance."""
    k = _check_inputs(log_pi, log_a, log_b)
    t_max = log_b.shape[0]
    log_filtered = np.empty((t_max, k))
    log_predicted = np.empty((t_max, k))
    log_scales = np.empty(t_max)

    log_prior = log_pi
    for t in range(t_max):
        log_predicted[t] = log_prior
        joint = log_prior + log_b[t]
        log_scales[t] = logsumexp(joint)
        if not np.isfinite(log_scales[t]):
            raise FloatingPointError(f"Observation {t} impossible sous le modèle")
        log_filtered[t] = joint - log_scales[t]
        # Prédiction de l'état du lendemain : P(S_{t+1} | F_t) = alpha_t . A
        log_prior = logsumexp(log_filtered[t][:, None] + log_a, axis=0)

    return ForwardResult(
        filtered=np.exp(log_filtered),
        predicted=np.exp(log_predicted),
        log_likelihood=float(log_scales.sum()),
        log_scales=log_scales,
    )


def forward_backward(log_pi: FloatArray, log_a: FloatArray, log_b: FloatArray) -> FloatArray:
    """Probabilités lissées P(S_t | x_0..x_{T-1}). Utilise le futur : analyse a posteriori."""
    fwd = forward_filter(log_pi, log_a, log_b)
    t_max, k = log_b.shape
    log_beta = np.zeros((t_max, k))
    for t in range(t_max - 2, -1, -1):
        log_beta[t] = logsumexp(log_a + (log_b[t + 1] + log_beta[t + 1])[None, :], axis=1)
    log_gamma = safe_log(fwd.filtered) + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    return np.exp(log_gamma)


def viterbi(log_pi: FloatArray, log_a: FloatArray, log_b: FloatArray) -> tuple[IntArray, float]:
    """Suite d'états la plus probable et sa log-probabilité jointe."""
    k = _check_inputs(log_pi, log_a, log_b)
    t_max = log_b.shape[0]
    delta = log_pi + log_b[0]
    backpointer = np.zeros((t_max, k), dtype=np.int64)
    for t in range(1, t_max):
        scores = delta[:, None] + log_a
        backpointer[t] = np.argmax(scores, axis=0)
        delta = scores[backpointer[t], np.arange(k)] + log_b[t]
    path = np.empty(t_max, dtype=np.int64)
    path[-1] = int(np.argmax(delta))
    for t in range(t_max - 1, 0, -1):
        path[t - 1] = backpointer[t, path[t]]
    return path, float(delta.max())


def predict_next_state(
    filtered_last: FloatArray, transmat: FloatArray, horizon: int = 1
) -> FloatArray:
    """Loi de l'état à l'horizon h : P(S_{t+h} | F_t) = alpha_t . A^h."""
    if horizon < 1:
        raise ValueError("L'horizon doit être >= 1")
    return np.asarray(filtered_last @ np.linalg.matrix_power(transmat, horizon), dtype=np.float64)


def stationary_distribution(transmat: FloatArray) -> FloatArray:
    """Loi invariante pi = pi A (vecteur propre à gauche associé à la valeur propre 1)."""
    eigvals, eigvecs = np.linalg.eig(transmat.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    vec = np.real(eigvecs[:, idx])
    vec = np.abs(vec) / np.abs(vec).sum()
    return np.asarray(vec, dtype=np.float64)


def expected_durations(transmat: FloatArray) -> FloatArray:
    """Durée moyenne de séjour dans chaque régime : 1 / (1 - a_ii) (loi géométrique)."""
    stay = np.diag(transmat)
    with np.errstate(divide="ignore"):
        return np.where(stay < 1.0, 1.0 / (1.0 - stay), np.inf)
