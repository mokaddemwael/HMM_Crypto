r"""Chapitre 3 : temps d'arrêt et martingales.

**Durée de séjour = temps d'arrêt.** Pour une chaîne de Markov entrée dans l'état i,
:math:`\tau_i = \inf\{n \ge 1 : Z_n \ne i\}` est un temps d'arrêt (on sait à chaque
date s'il a eu lieu). Par la propriété de Markov, :math:`P(\tau_i = n) = a_{ii}^{n-1}
(1 - a_{ii})` : loi géométrique, d'espérance :math:`1/(1 - a_{ii})`. On compare cette
loi aux durées observées.

**Théorème d'arrêt.** Si :math:`(M_n)` est une martingale et :math:`\tau` un temps
d'arrêt borné, alors :math:`E[M_\tau] = M_0`. Conséquence pratique : aucune règle de
sortie (take-profit / stop-loss) ne crée d'espérance de gain sur un actif dont le
prix est une martingale. :func:`optional_stopping` le vérifie par simulation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def run_lengths(path: NDArray[np.int64]) -> pd.DataFrame:
    """Séjours successifs (état, durée). Le premier et le dernier séjour sont censurés
    (on ne voit ni leur début ni leur fin) et sont donc exclus."""
    values = np.asarray(path)
    if len(values) == 0:
        return pd.DataFrame(columns=["etat", "duree"])
    change = np.flatnonzero(np.diff(values) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(values)]])
    frame = pd.DataFrame({"etat": values[starts], "duree": ends - starts})
    return frame.iloc[1:-1].reset_index(drop=True)


def sojourn_table(path: NDArray[np.int64], transmat: NDArray[np.float64]) -> pd.DataFrame:
    """Durées de séjour observées comparées à la loi géométrique de la chaîne."""
    runs = run_lengths(path)
    rows = []
    for state in range(transmat.shape[0]):
        d = runs.loc[runs["etat"] == state, "duree"].to_numpy(dtype=np.float64)
        stay = float(transmat[state, state])
        rows.append(
            {
                "etat": state,
                "nb_sejours": len(d),
                "duree_moyenne_observee": float(d.mean()) if len(d) else np.nan,
                "duree_moyenne_theorique": 1 / (1 - stay) if stay < 1 else np.inf,
                "p_duree_1_observee": float((d == 1).mean()) if len(d) else np.nan,
                "p_duree_1_theorique": 1 - stay,
            }
        )
    return pd.DataFrame(rows).set_index("etat")


def optional_stopping(
    rng: np.random.Generator,
    n_paths: int = 20_000,
    n_steps: int = 250,
    sigma: float = 0.03,
    take_profit: float = 1.10,
    stop_loss: float = 0.90,
) -> dict[str, float]:
    r"""Martingale :math:`M_n = \exp(\sigma W_n - \sigma^2 n / 2)` arrêtée à
    :math:`\tau = \min(\inf\{n : M_n \ge tp \text{ ou } M_n \le sl\}, N)` (borné)."""
    shocks = sigma * rng.standard_normal((n_paths, n_steps)) - 0.5 * sigma**2
    paths = np.exp(np.cumsum(shocks, axis=1))
    hit = (paths >= take_profit) | (paths <= stop_loss)
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), n_steps - 1)
    stopped = paths[np.arange(n_paths), first]
    return {
        "esperance_M_tau": float(stopped.mean()),
        "erreur_type": float(stopped.std(ddof=1) / np.sqrt(n_paths)),
        "M_0": 1.0,
        "proba_take_profit": float((stopped >= take_profit).mean()),
        "proba_stop_loss": float((stopped <= stop_loss).mean()),
        "duree_moyenne_tau": float(first.mean() + 1),
    }
