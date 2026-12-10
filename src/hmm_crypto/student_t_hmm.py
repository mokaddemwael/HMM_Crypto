"""Hidden Markov Model with multivariate Student-t emissions.

Motivation
----------
Task 2 showed that BTC/ETH log-returns are far from Gaussian (excess kurtosis
~12–15, Student-t ν ≈ 2.5). A Gaussian HMM then stacks extra states to
approximate fat tails. Student-t emissions absorb the tails inside each regime.

Model
-----
x_t | s_t = k  ~  t_{ν_k}(μ_k, Σ_k)

Equivalent scale-mixture representation (used by EM):
    u_t | s_t = k  ~  Gamma(ν_k/2, ν_k/2)
    x_t | u_t, s_t = k  ~  N(μ_k, Σ_k / u_t)

E-step (given current parameters)
    γ_t(k)  = P(s_t = k | x_{1:T})           via scaled Forward-Backward
    u_t(k)  = (ν_k + d) / (ν_k + δ_t(k))     δ = Mahalanobis distance

M-step
    μ_k, Σ_k  updated with weights γ_t(k) · u_t(k)
    π, A      as in the Gaussian HMM
    ν_k       optional: 1-D search on the expected complete log-likelihood
              (default: fixed ν, typically 3–5)

Inference API mirrors GaussianHMM: filter_proba, predict_next_proba, decode,
score, aic, bic. Same causality rules apply.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.special import digamma, gammaln

from .hmm import FitHistory

CovarianceType = Literal["full", "diag"]


def _log_student_t(X: np.ndarray, mean: np.ndarray, cov: np.ndarray, nu: float) -> np.ndarray:
    """log t_ν(x; μ, Σ) for all rows of X. Returns shape (T,)."""
    T, d = X.shape
    L = np.linalg.cholesky(cov)
    diff = X - mean
    z = np.linalg.solve(L, diff.T)
    maha = np.sum(z**2, axis=0)
    log_det = 2.0 * np.sum(np.log(np.diag(L)))
    # log Γ((ν+d)/2) - log Γ(ν/2) - (d/2) log(ν π) - ½ log|Σ| - ((ν+d)/2) log(1 + δ/ν)
    return (
        gammaln(0.5 * (nu + d))
        - gammaln(0.5 * nu)
        - 0.5 * d * np.log(nu * np.pi)
        - 0.5 * log_det
        - 0.5 * (nu + d) * np.log1p(maha / nu)
    )


def _maha(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mean).T)
    return np.sum(z**2, axis=0)


def _update_nu(nu_init: float, d: int, mean_log_u: float, mean_u: float) -> float:
    """1-D search for ν that maximises the expected complete log-likelihood term in ν.

    Stationarity condition (Peel & McLachlan / Liu–Rubin style):
        digamma(ν/2) - log(ν/2) + 1 + mean(log u - u) + digamma((ν+d)/2) - digamma(ν/2 wait)
    We maximise f(ν) = -gammaln(ν/2) + (ν/2) log(ν/2) + (ν/2) * mean(log u - u)
                      + const involving digamma from E[log u].
    Practical approach: grid search on a safe interval [2.1, 40].
    """
    # E[log u - u] from the E-step averages
    score = mean_log_u - mean_u

    def objective(nu: float) -> float:
        # expected complete-data log-lik contribution in ν (up to additive const)
        return float(
            -gammaln(0.5 * nu)
            + 0.5 * nu * np.log(0.5 * nu)
            + 0.5 * nu * score
            + gammaln(0.5 * (nu + d))  # from the Gaussian scale-mixture normaliser average
            - 0.5 * (nu + d) * digamma(0.5 * (nu + d))  # rough; grid is robust enough
        )

    grid = np.concatenate([
        np.linspace(2.1, 8.0, 40),
        np.linspace(8.0, 40.0, 20),
    ])
    vals = [objective(n) for n in grid]
    return float(grid[int(np.argmax(vals))])


class StudentTHMM:
    """HMM with multivariate Student-t emissions (EM with latent scale weights)."""

    def __init__(
        self,
        n_states: int = 2,
        covariance_type: CovarianceType = "full",
        n_iter: int = 200,
        tol: float = 1e-4,
        n_init: int = 5,
        min_covar: float = 1e-4,
        transition_prior: float = 1e-2,
        df: float = 3.0,
        estimate_df: bool = False,
        random_state: int | None = None,
    ) -> None:
        if n_states < 1:
            raise ValueError("n_states must be >= 1")
        if df <= 2.0 and not estimate_df:
            # need finite variance for stable Σ updates; allow 2.1+
            raise ValueError("df must be > 2 for finite variance (got df={})".format(df))
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.tol = tol
        self.n_init = n_init
        self.min_covar = min_covar
        self.transition_prior = transition_prior
        self.df = float(df)
        self.estimate_df = estimate_df
        self.random_state = random_state

        self.startprob_: np.ndarray | None = None
        self.transmat_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covars_: np.ndarray | None = None
        self.dfs_: np.ndarray | None = None  # (K,) degrees of freedom per state
        self.history_: FitHistory | None = None
        self.n_features_: int | None = None

    # ------------------------------------------------------------------ #
    def set_params(self, startprob, transmat, means, covars, dfs=None) -> "StudentTHMM":
        startprob = np.asarray(startprob, dtype=float)
        transmat = np.asarray(transmat, dtype=float)
        means = np.atleast_2d(np.asarray(means, dtype=float))
        covars = np.asarray(covars, dtype=float)
        K, d = means.shape
        if covars.ndim == 2:
            covars = np.stack([np.diag(c) for c in covars])
        self.n_states, self.n_features_ = K, d
        self.startprob_, self.transmat_ = startprob, transmat
        self.means_, self.covars_ = means, covars
        self.dfs_ = np.full(K, self.df) if dfs is None else np.asarray(dfs, dtype=float)
        return self

    def _check_fitted(self) -> None:
        if self.means_ is None:
            raise RuntimeError("Model is not fitted. Call fit() or set_params() first.")

    @staticmethod
    def _as_2d(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or inf; clean the features first.")
        return X

    # ------------------------------------------------------------------ #
    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        T, d = X.shape
        out = np.empty((T, self.n_states))
        for j in range(self.n_states):
            out[:, j] = _log_student_t(X, self.means_[j], self.covars_[j], self.dfs_[j])
        return out

    def _forward_scaled(self, log_b: np.ndarray):
        T, K = log_b.shape
        c = log_b.max(axis=1)
        b = np.exp(log_b - c[:, None])
        A = self.transmat_
        alpha = np.empty((T, K))
        s = np.empty(T)
        a = self.startprob_ * b[0]
        s[0] = a.sum()
        alpha[0] = a / s[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ A) * b[t]
            s[t] = a.sum()
            alpha[t] = a / s[t]
        ll = float(np.sum(np.log(s)) + np.sum(c))
        return alpha, s, b, ll

    def _backward_scaled(self, b: np.ndarray, s: np.ndarray) -> np.ndarray:
        T, K = b.shape
        A = self.transmat_
        beta = np.ones((T, K))
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (b[t + 1] * beta[t + 1])) / s[t + 1]
        return beta

    def _e_step(self, X: np.ndarray):
        """Returns gamma, xi_sum, u (latent scales), ll."""
        d = X.shape[1]
        log_b = self._log_emission(X)
        alpha, s, b, ll = self._forward_scaled(log_b)
        beta = self._backward_scaled(b, s)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        w = (b[1:] * beta[1:]) / s[1:, None]
        xi_sum = self.transmat_ * (alpha[:-1].T @ w)

        # Latent scale weights u_t(k) = (ν_k + d) / (ν_k + Mahalanobis_t(k))
        u = np.empty_like(gamma)
        for j in range(self.n_states):
            maha = _maha(X, self.means_[j], self.covars_[j])
            nu = self.dfs_[j]
            u[:, j] = (nu + d) / (nu + maha)
        return gamma, xi_sum, u, ll

    def _m_step(self, X: np.ndarray, gamma: np.ndarray, xi_sum: np.ndarray, u: np.ndarray) -> None:
        K, d = self.n_states, X.shape[1]
        self.startprob_ = np.clip(gamma[0], 1e-12, None)
        self.startprob_ /= self.startprob_.sum()
        counts = xi_sum + self.transition_prior
        self.transmat_ = counts / counts.sum(axis=1, keepdims=True)

        # Weighted by γ · u (Student-t M-step)
        wu = gamma * u
        Nk = wu.sum(axis=0) + 1e-12
        self.means_ = (wu.T @ X) / Nk[:, None]
        covars = np.empty((K, d, d))
        for j in range(K):
            diff = X - self.means_[j]
            # Σ_j = sum_t γ_tj u_tj (x-μ)(x-μ)^T  /  sum_t γ_tj
            # (denominator = sum γ, not sum γu — standard for t-mixtures)
            C = (wu[:, j, None] * diff).T @ diff / (gamma[:, j].sum() + 1e-12)
            if self.covariance_type == "diag":
                C = np.diag(np.diag(C))
            covars[j] = C + self.min_covar * np.eye(d)
        self.covars_ = covars

        if self.estimate_df:
            for j in range(K):
                w = gamma[:, j]
                wsum = w.sum() + 1e-12
                mean_u = float((w * u[:, j]).sum() / wsum)
                # E[log u | ...] = digamma((ν+d)/2) - log((ν+δ)/2) ... use digamma approx via current u
                # Practical: mean(log u) under the posterior weight
                mean_log_u = float((w * np.log(np.clip(u[:, j], 1e-300, None))).sum() / wsum)
                self.dfs_[j] = np.clip(_update_nu(self.dfs_[j], d, mean_log_u, mean_u), 2.1, 40.0)

    def _init_params(self, X: np.ndarray, rng: np.random.Generator) -> None:
        T, d = X.shape
        K = self.n_states
        centers = [X[rng.integers(T)]]
        for _ in range(1, K):
            d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(T, 1 / T)
            centers.append(X[rng.choice(T, p=probs)])
        centers = np.array(centers)
        labels = np.zeros(T, dtype=int)
        for _ in range(10):
            labels = np.argmin(((X[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
            for j in range(K):
                if np.any(labels == j):
                    centers[j] = X[labels == j].mean(axis=0)
        global_cov = np.atleast_2d(np.cov(X.T)) + self.min_covar * np.eye(d)
        covars = np.empty((K, d, d))
        for j in range(K):
            pts = X[labels == j]
            C = np.atleast_2d(np.cov(pts.T)) if len(pts) > d + 1 else global_cov.copy()
            if self.covariance_type == "diag":
                C = np.diag(np.diag(C))
            covars[j] = C + self.min_covar * np.eye(d)
        self.means_, self.covars_ = centers, covars
        self.dfs_ = np.full(K, max(self.df, 2.1))
        self.startprob_ = np.full(K, 1.0 / K)
        A = np.full((K, K), 0.1 / max(K - 1, 1)) if K > 1 else np.ones((1, 1))
        if K > 1:
            np.fill_diagonal(A, 0.9)
        self.transmat_ = A

    def fit(self, X: np.ndarray) -> "StudentTHMM":
        X = self._as_2d(X)
        T, d = X.shape
        if T < 2 * self.n_states:
            raise ValueError("Not enough observations for this number of states.")
        self.n_features_ = d
        rng = np.random.default_rng(self.random_state)

        best_ll, best = -np.inf, None
        for _ in range(self.n_init):
            self._init_params(X, rng)
            hist = FitHistory()
            prev = -np.inf
            for it in range(self.n_iter):
                gamma, xi_sum, u, ll = self._e_step(X)
                hist.log_likelihoods.append(ll)
                if ll - prev < self.tol and it > 0:
                    hist.converged = True
                    break
                prev = ll
                self._m_step(X, gamma, xi_sum, u)
            hist.n_iter = len(hist.log_likelihoods)
            final_ll = hist.log_likelihoods[-1]
            if final_ll > best_ll:
                best_ll = final_ll
                best = (
                    self.startprob_.copy(),
                    self.transmat_.copy(),
                    self.means_.copy(),
                    self.covars_.copy(),
                    self.dfs_.copy(),
                    hist,
                )
        (self.startprob_, self.transmat_, self.means_, self.covars_,
         self.dfs_, self.history_) = best
        return self

    # ------------------------------------------------------------------ #
    def score(self, X: np.ndarray) -> float:
        self._check_fitted()
        X = self._as_2d(X)
        _, _, _, ll = self._forward_scaled(self._log_emission(X))
        return ll

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        gamma, _, _, _ = self._e_step(self._as_2d(X))
        return gamma

    def filter_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        alpha, _, _, _ = self._forward_scaled(self._log_emission(self._as_2d(X)))
        return alpha

    def predict_next_proba(self, X: np.ndarray) -> np.ndarray:
        return self.filter_proba(X) @ self.transmat_

    def decode(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        self._check_fitted()
        X = self._as_2d(X)
        log_b = self._log_emission(X)
        T, K = log_b.shape
        log_A = np.log(np.clip(self.transmat_, 1e-300, None))
        delta = np.empty((T, K))
        psi = np.zeros((T, K), dtype=int)
        delta[0] = np.log(np.clip(self.startprob_, 1e-300, None)) + log_b[0]
        for t in range(1, T):
            cand = delta[t - 1][:, None] + log_A
            psi[t] = np.argmax(cand, axis=0)
            delta[t] = cand[psi[t], np.arange(K)] + log_b[t]
        path = np.empty(T, dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path, float(delta[-1, path[-1]])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.decode(X)[0]

    def n_parameters(self) -> int:
        K, d = self.n_states, self.n_features_
        cov = K * d * (d + 1) // 2 if self.covariance_type == "full" else K * d
        extra = K if self.estimate_df else 0  # ν_k free or fixed
        return (K - 1) + K * (K - 1) + K * d + cov + extra

    def aic(self, X: np.ndarray) -> float:
        return -2.0 * self.score(X) + 2.0 * self.n_parameters()

    def bic(self, X: np.ndarray) -> float:
        T = self._as_2d(X).shape[0]
        return -2.0 * self.score(X) + self.n_parameters() * np.log(T)

    def expected_durations(self) -> np.ndarray:
        self._check_fitted()
        return 1.0 / np.clip(1.0 - np.diag(self.transmat_), 1e-12, None)

    def sample(self, n: int, random_state: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Draw (X, states) from the Student-t HMM (scale-mixture sampling)."""
        self._check_fitted()
        rng = np.random.default_rng(random_state)
        K, d = self.means_.shape
        states = np.empty(n, dtype=int)
        X = np.empty((n, d))
        states[0] = rng.choice(K, p=self.startprob_)
        for t in range(n):
            if t > 0:
                states[t] = rng.choice(K, p=self.transmat_[states[t - 1]])
            k = states[t]
            # u ~ Gamma(ν/2, rate=ν/2)  =>  E[u]=1 ; then x|u ~ N(μ, Σ/u)
            u = rng.gamma(self.dfs_[k] / 2.0, 2.0 / self.dfs_[k])
            X[t] = rng.multivariate_normal(self.means_[k], self.covars_[k] / u)
        return X, states
