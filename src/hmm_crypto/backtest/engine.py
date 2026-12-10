r"""Moteur de backtest journalier avec frais et glissement.

**Convention temporelle (anti-fuite).** ``position[t]`` est l'exposition détenue
pendant le jour t, c'est-à-dire de la clôture de t-1 à la clôture de t. Elle doit
être décidée avec l'information disponible à la clôture de t-1 (filtration
:math:`\mathcal F_{t-1}`) : le processus de position est **prévisible**.

**Lien avec le cours (chapitre 4, intégrale stochastique).** Une position constante
sur chaque intervalle ]t-1, t] et :math:`\mathcal F_{t-1}`-mesurable est un processus
élémentaire :math:`H = \sum_t \theta_t \mathbf 1_{]t-1, t]}` ; le gain brut de la
stratégie est alors l'intégrale stochastique discrète

.. math:: (H \cdot S)_T = \sum_t \theta_t (S_t - S_{t-1}),

ici écrite en rendements : ``gross[t] = position[t] * r[t]``. La prévisibilité de
θ est exactement ce qui rend ce gain « non anticipant ».

**Coûts.** À chaque changement d'exposition, on paie ``(frais + glissement)`` en
points de base sur le montant échangé : ``cost[t] = |position[t] - position[t-1]| * c``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostModel:
    fees_bps: float = 10.0
    slippage_bps: float = 5.0

    @property
    def rate(self) -> float:
        """Coût proportionnel par unité d'exposition échangée."""
        return (self.fees_bps + self.slippage_bps) / 1e4


def simple_returns(close: pd.Series) -> pd.Series:
    """r[t] = C_t / C_{t-1} - 1 (rendement du jour t, réalisé à la clôture de t)."""
    return close.pct_change().rename("rendement_actif")


def run_backtest(
    positions: pd.Series,
    returns: pd.Series,
    costs: CostModel,
    initial_position: float = 0.0,
) -> pd.DataFrame:
    """Applique une suite de positions à une suite de rendements.

    Renvoie un tableau journalier : position, rendement de l'actif, gain brut,
    coût, gain net et valeur du portefeuille (base 1).
    """
    if not positions.index.equals(returns.index):
        raise ValueError("positions et returns doivent avoir exactement le même index")
    pos = positions.astype(float)
    if not np.isfinite(pos.to_numpy()).all() or (pos.abs() > 1).any():
        raise ValueError("Positions finies dans [-1, 1] attendues (pas de levier)")
    ret = returns.astype(float)
    if not np.isfinite(ret.to_numpy()).all():
        raise ValueError("Rendements non finis : retirer la première date ou les trous")

    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0] - initial_position)
    gross = pos * ret
    cost = turnover * costs.rate
    net = gross - cost
    return pd.DataFrame(
        {
            "position": pos,
            "rendement_actif": ret,
            "rotation": turnover,
            "gain_brut": gross,
            "cout": cost,
            "gain_net": net,
            "valeur": (1.0 + net).cumprod(),
        },
        index=positions.index,
    )
