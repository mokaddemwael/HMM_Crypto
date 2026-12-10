r"""LSTM-HMM : HMM gaussien dont les transitions et la volatilité des émissions
dépendent du contexte temporel, appris par un LSTM (extension avancée du sujet).

**Modèle.** États cachés S_t ∈ {0..K-1}. Un LSTM lit les entrées u_1..u_t (connues à
la clôture de t) et produit un état h_t. Alors, pour t ≥ 1 :

.. math::

    P(S_{t+1} = j \mid S_t = i, h_t) = \mathrm{softmax}_j\big(\log a_{ij} + g_\theta(h_t)_{ij}\big),

    x_t \mid S_t = k, h_{t-1} \sim \mathcal N\big(\mu_k,\; e^{2 s_{k,t}} \Sigma_k\big),
    \qquad s_{k,t} = c \tanh\big(f_\theta(h_{t-1})_k\big).

- A = (a_ij) et (μ_k, Σ_k) partent du GaussianHMM retenu ; g et f sont des couches
  linéaires **initialisées à zéro** : à l'initialisation, le LSTM-HMM est
  exactement ce HMM (initialisation résiduelle). Tout écart mesuré vient du LSTM.
- s_{k,t} borné par c (``max_log_scale``) : la volatilité d'un régime peut varier
  d'un facteur e^{±c} selon le contexte (effet de type GARCH à l'intérieur d'un régime).

**Causalité.** h_t ne dépend que de u_1..u_t (LSTM unidirectionnel) ; la transition
t → t+1 et l'échelle de l'émission t+1 n'utilisent que h_t. Les probabilités
filtrées restent donc des quantités adaptées à F_t (test dédié).

**Apprentissage.** Maximisation par gradient (Adam) de la vraisemblance exacte
log p(x_1..x_T), calculée par l'algorithme Forward en espace logarithmique
(différentiable). Pénalité L2 sur le LSTM et les têtes, arrêt anticipé sur le
log-score de validation (chaîne continue apprentissage → validation).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

FloatArray = NDArray[np.float64]
_EPS = 1e-8
DTYPE = torch.float64


@dataclass(frozen=True)
class LSTMHMMOutput:
    """Sorties numpy alignées sur les conventions du projet.

    - ``filtered[t]`` = P(S_t | F_t) ; ``predicted[t]`` = P(S_t | F_{t-1}) ;
    - ``transmats[t]`` = A_t régissant le passage t-1 → t (``transmats[0]`` inutilisé) ;
    - ``log_scale[t, k]`` = s_{k,t} (0 si émissions statiques) ;
    - ``log_scales[t]`` = ln p(x_t | F_{t-1}).
    """

    filtered: FloatArray
    predicted: FloatArray
    transmats: FloatArray
    log_scale: FloatArray
    log_scales: FloatArray


class LSTMHMM(nn.Module):
    def __init__(
        self,
        startprob: FloatArray,
        transmat: FloatArray,
        means: FloatArray,
        covars: FloatArray,
        n_inputs: int,
        hidden: int = 16,
        dynamic_emissions: bool = True,
        dropout: float = 0.1,
        max_log_scale: float = 1.0,
    ) -> None:
        super().__init__()
        k, d = means.shape
        self.n_states, self.n_features = k, d
        self.dynamic_emissions = dynamic_emissions
        self.max_log_scale = max_log_scale
        pi = np.clip(startprob, _EPS, None)
        self.register_buffer("log_pi", torch.tensor(np.log(pi / pi.sum()), dtype=DTYPE))
        self.base_logits = nn.Parameter(
            torch.tensor(np.log(np.clip(transmat, _EPS, None)), dtype=DTYPE)
        )
        self.means = nn.Parameter(torch.tensor(means, dtype=DTYPE))
        chol = np.linalg.cholesky(covars)
        self.chol_lower = nn.Parameter(torch.tensor(np.tril(chol, -1), dtype=DTYPE))
        self.chol_logdiag = nn.Parameter(
            torch.tensor(np.log(np.diagonal(chol, axis1=1, axis2=2)), dtype=DTYPE)
        )
        self.lstm = nn.LSTM(n_inputs, hidden, batch_first=True, dtype=DTYPE)
        self.drop = nn.Dropout(dropout)
        self.trans_head = nn.Linear(hidden, k * k, dtype=DTYPE)
        self.scale_head = nn.Linear(hidden, k, dtype=DTYPE)
        for head in (self.trans_head, self.scale_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    # ------------------------------------------------------------------ paramètres
    def scale_tril(self) -> torch.Tensor:
        lower = torch.tril(self.chol_lower, diagonal=-1)
        return lower + torch.diag_embed(torch.exp(self.chol_logdiag))

    def covariances(self) -> FloatArray:
        lt = self.scale_tril().detach()
        return np.asarray((lt @ lt.transpose(-1, -2)).numpy(), dtype=np.float64)

    def neural_parameters(self) -> list[nn.Parameter]:
        return [
            *self.lstm.parameters(),
            *self.trans_head.parameters(),
            *self.scale_head.parameters(),
        ]

    def hmm_parameters(self) -> list[nn.Parameter]:
        return [self.base_logits, self.means, self.chol_lower, self.chol_logdiag]

    # ------------------------------------------------------------------ calcul
    def run(self, x: torch.Tensor, u: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward complet. x : (T, d) observations ; u : (T, p) entrées du LSTM."""
        t_max = x.shape[0]
        k, d = self.n_states, self.n_features
        h, _ = self.lstm(u.unsqueeze(0))
        h = self.drop(h[0])  # (T, H) ; h[t] résume u_1..u_t
        # log A pour le passage t -> t+1, calculé à partir de h[t]
        logits = self.base_logits.unsqueeze(0) + self.trans_head(h).view(t_max, k, k)
        log_a_next = torch.log_softmax(logits, dim=-1)
        # Échelle de l'émission de t, calculée à partir de h[t-1] (0 pour t = 0)
        if self.dynamic_emissions:
            s = self.max_log_scale * torch.tanh(self.scale_head(h))
            log_scale = torch.cat([torch.zeros(1, k, dtype=DTYPE), s[:-1]], dim=0)
        else:
            log_scale = torch.zeros(t_max, k, dtype=DTYPE)
        # log N(x_t ; mu_k, e^{2 s} Sigma_k)
        lt = self.scale_tril()
        diff = (x.unsqueeze(1) - self.means.unsqueeze(0)).permute(1, 2, 0)  # (K, d, T)
        z = torch.linalg.solve_triangular(lt, diff, upper=False)
        maha = (z**2).sum(dim=1).T  # (T, K)
        log_det = 2.0 * self.chol_logdiag.sum(dim=-1)  # (K,)
        log_b = -0.5 * (
            d * math.log(2 * math.pi)
            + log_det.unsqueeze(0)
            + 2.0 * d * log_scale
            + maha * torch.exp(-2.0 * log_scale)
        )
        # Algorithme Forward (espace log)
        log_filt: list[torch.Tensor] = []
        log_pred: list[torch.Tensor] = []
        log_c: list[torch.Tensor] = []
        prior: torch.Tensor = self.get_buffer("log_pi")
        for t in range(t_max):
            if t > 0:
                prior = torch.logsumexp(log_filt[-1].unsqueeze(1) + log_a_next[t - 1], dim=0)
            joint = prior + log_b[t]
            c = torch.logsumexp(joint, dim=0)
            log_pred.append(prior)
            log_filt.append(joint - c)
            log_c.append(c)
        return {
            "log_scales": torch.stack(log_c),
            "log_filtered": torch.stack(log_filt),
            "log_predicted": torch.stack(log_pred),
            "log_a_next": log_a_next,
            "log_scale": log_scale,
        }

    def infer(self, x: FloatArray, u: FloatArray) -> LSTMHMMOutput:
        """Inférence sans gradient (mode évaluation, pas de dropout)."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            out = self.run(torch.tensor(x, dtype=DTYPE), torch.tensor(u, dtype=DTYPE))
        self.train(was_training)
        a_next = torch.exp(out["log_a_next"]).numpy()
        base = torch.softmax(self.base_logits.detach(), dim=-1).numpy()
        transmats = np.concatenate([base[None], a_next[:-1]], axis=0)  # A_t : t-1 -> t
        return LSTMHMMOutput(
            filtered=np.exp(out["log_filtered"].numpy()),
            predicted=np.exp(out["log_predicted"].numpy()),
            transmats=np.asarray(transmats, dtype=np.float64),
            log_scale=out["log_scale"].numpy(),
            log_scales=out["log_scales"].numpy(),
        )


@dataclass(frozen=True)
class TrainResult:
    model: LSTMHMM
    best_epoch: int
    best_validation: float
    history: tuple[tuple[float, float], ...]  # (log-score/jour apprentissage, validation)


def train_lstm_hmm(
    model: LSTMHMM,
    x_fit: FloatArray,
    u_fit: FloatArray,
    x_all: FloatArray,
    u_all: FloatArray,
    validation: slice,
    epochs: int = 300,
    lr: float = 5e-3,
    weight_decay: float = 1e-3,
    patience: int = 25,
    seed: int = 0,
    clip_norm: float = 5.0,
    restore_best: bool = True,
) -> TrainResult:
    """Adam sur -log-vraisemblance/jour de l'apprentissage ; arrêt anticipé sur la validation.

    La validation est évaluée en filtrant toute la série depuis le début (continuité
    de la chaîne), puis en moyennant ln p(x_t | F_{t-1}) sur ``validation``.

    ``restore_best=False`` : nombre d'époques fixé à l'avance (``epochs``), sans arrêt
    anticipé ; on garde le modèle final (ré-entraînement après choix de e*).
    """
    torch.manual_seed(seed)
    xf, uf = torch.tensor(x_fit, dtype=DTYPE), torch.tensor(u_fit, dtype=DTYPE)
    optimizer = torch.optim.Adam(
        [
            {"params": model.neural_parameters(), "weight_decay": weight_decay},
            {"params": model.hmm_parameters(), "weight_decay": 0.0},
        ],
        lr=lr,
    )
    best_state: dict[str, Any] = copy.deepcopy(model.state_dict())
    best_val = float(model.infer(x_all, u_all).log_scales[validation].mean())
    best_epoch, wait = 0, 0
    history: list[tuple[float, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = -model.run(xf, uf)["log_scales"].mean()
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        val = float(model.infer(x_all, u_all).log_scales[validation].mean())
        history.append((-float(loss.detach()), val))
        if val > best_val + 1e-5:
            best_val, best_epoch, wait = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if restore_best and wait >= patience:
                break
    if restore_best:
        model.load_state_dict(best_state)
    return TrainResult(model, best_epoch, best_val, tuple(history))
