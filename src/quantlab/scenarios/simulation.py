"""Simulation de scénarios futurs par bootstrap par blocs.

Principe : on reprend les rendements quotidiens passés d'une stratégie (nets de coûts) et on
les rebat au hasard, par blocs de ~1 mois, pour fabriquer des milliers d'avenirs possibles.
Les blocs conservent une partie de la mémoire du marché (périodes calmes ou agitées qui durent).

Ce ne sont PAS des prédictions : on suppose que l'avenir ressemble au passé observé, rien de plus.
Le rendement moyen historique est souvent une question de chance ; le mode de rendement
permet de le réduire ou de l'annuler pour ne regarder que le risque.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

TRADING_DAYS = {"6 mois": 126, "1 an": 252, "5 ans": 1260}
HORIZONS = TRADING_DAYS


class DriftMode(str, Enum):
    HISTORICAL = "Rendement historique"
    HALF = "Rendement historique réduit de moitié"
    ZERO = "Rendement nul (on ne regarde que le risque)"


def _target_mean(hist_mean: float, mode: DriftMode) -> float:
    return {DriftMode.HISTORICAL: hist_mean, DriftMode.HALF: hist_mean / 2, DriftMode.ZERO: 0.0}[
        mode
    ]


def trim_warmup(returns: pd.Series) -> pd.Series:
    """Retire la période de démarrage où la stratégie n'était pas encore investie.

    Les stratégies à fenêtre (moyenne mobile, momentum, optimisation) n'ont pas de position
    pendant leurs premiers mois : ces zéros ne sont pas de vrais rendements.
    """
    r = returns.dropna()
    nonzero = np.flatnonzero(r.to_numpy() != 0.0)
    return r.iloc[nonzero[0] :] if len(nonzero) else r.iloc[0:0]


def simulate_equity_paths(
    returns: pd.Series,
    horizon_days: int,
    n_paths: int = 5000,
    block_length: int = 21,
    drift: DriftMode = DriftMode.HISTORICAL,
    seed: int = 42,
) -> np.ndarray:
    """Trajectoires de valeur (base 1), tableau (n_paths, horizon_days)."""
    r = returns.dropna().to_numpy(dtype=float)
    if len(r) < 2 * block_length:
        raise ValueError("Historique trop court pour simuler des scénarios")
    if horizon_days < 1 or n_paths < 1 or block_length < 1:
        raise ValueError("horizon, nombre de simulations et taille de bloc doivent être positifs")

    hist_mean = r.mean()
    r = r - hist_mean + _target_mean(hist_mean, drift)

    rng = np.random.default_rng(seed)
    n_blocks = -(-horizon_days // block_length)
    starts = rng.integers(0, len(r), size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_length)) % len(r)  # blocs circulaires
    sampled = r[idx.reshape(n_paths, -1)[:, :horizon_days]]
    return np.cumprod(1.0 + sampled, axis=1)


@dataclass(frozen=True)
class ScenarioSummary:
    horizon_days: int
    p10: float  # rendement total, mauvais cas (10 % des scénarios font pire)
    p50: float  # scénario médian
    p90: float  # bon cas (10 % des scénarios font mieux)
    prob_loss: float  # probabilité de finir sous la mise de départ
    prob_drawdown_20: float  # probabilité de subir à un moment une baisse d'au moins 20 %
    annualized_median: float


def summarize_horizon(paths: np.ndarray, horizon_days: int) -> ScenarioSummary:
    """Résumé à un horizon donné (les trajectoires peuvent être plus longues)."""
    if horizon_days > paths.shape[1]:
        raise ValueError("Horizon plus long que les trajectoires simulées")
    eq = paths[:, :horizon_days]
    terminal = eq[:, -1] - 1.0
    running_max = np.maximum(np.maximum.accumulate(eq, axis=1), 1.0)  # départ à 1
    worst_dd = (eq / running_max).min(axis=1) - 1.0
    p10, p50, p90 = np.percentile(terminal, [10, 50, 90])
    years = horizon_days / 252
    ann = (1.0 + p50) ** (1.0 / years) - 1.0 if p50 > -1 else -1.0
    return ScenarioSummary(
        horizon_days=horizon_days,
        p10=float(p10),
        p50=float(p50),
        p90=float(p90),
        prob_loss=float((terminal < 0).mean()),
        prob_drawdown_20=float((worst_dd <= -0.20).mean()),
        annualized_median=float(ann),
    )


def fan_percentiles(
    paths: np.ndarray, horizon_days: int, levels: tuple[float, ...] = (10, 25, 50, 75, 90)
) -> pd.DataFrame:
    """Percentiles de la valeur au fil du temps (index = jours ouvrés, colonnes = niveaux)."""
    eq = paths[:, :horizon_days]
    q = np.percentile(eq, levels, axis=0).T
    out = pd.DataFrame(q, columns=[f"p{int(lv)}" for lv in levels])
    out.index = np.arange(1, horizon_days + 1)
    return out
