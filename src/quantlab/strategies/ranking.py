"""Construction de poids à partir d'un score en coupe transversale."""

from __future__ import annotations

import numpy as np
import pandas as pd


def quantile_weights(
    scores: pd.DataFrame, quantile: float = 0.3, long_short: bool = False
) -> pd.DataFrame:
    """Poids à partir de scores (plus haut = plus attractif), date par date.

    - Long only : poids égaux sur les `quantile` meilleurs actifs (somme = 1).
    - Long/short : +0.5 réparti sur les meilleurs, -0.5 sur les moins bons (somme = 0).
    Les dates sans score valide donnent des poids nuls (cash).
    """
    if not 0 < quantile <= 0.5 and long_short:
        raise ValueError("quantile doit être dans ]0, 0.5] en long/short")
    if not 0 < quantile <= 1:
        raise ValueError("quantile doit être dans ]0, 1]")

    values = scores.to_numpy(dtype=float)
    weights = np.zeros_like(values)

    for i, row in enumerate(values):
        valid = ~np.isnan(row)
        n_valid = int(valid.sum())
        if n_valid == 0:
            continue
        n_pick = max(1, int(np.floor(quantile * n_valid)))
        if long_short and n_valid < 2:
            continue
        order = np.argsort(np.where(valid, row, -np.inf), kind="stable")  # croissant
        valid_order = order[-n_valid:]  # indices valides triés du pire au meilleur
        longs = valid_order[-n_pick:]
        if long_short:
            shorts = valid_order[:n_pick]
            weights[i, longs] = 0.5 / n_pick
            weights[i, shorts] = -0.5 / n_pick
        else:
            weights[i, longs] = 1.0 / n_pick

    return pd.DataFrame(weights, index=scores.index, columns=scores.columns)
