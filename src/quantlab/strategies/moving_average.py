"""Croisement de moyennes mobiles."""

from __future__ import annotations

import pandas as pd

from quantlab.strategies.base import Strategy


class MovingAverageCrossover(Strategy):
    """Long quand la moyenne mobile courte est au-dessus de la longue.

    Chaque actif est traité indépendamment, puis le capital est réparti à
    poids égal entre les actifs en position (le reste reste en cash).
    Avec `long_short=True`, la position est -1 quand la courte est sous la longue.
    """

    def __init__(self, fast: int = 50, slow: int = 200, long_short: bool = False):
        if fast >= slow:
            raise ValueError("fast doit être strictement inférieur à slow")
        self.fast = fast
        self.slow = slow
        self.long_short = long_short

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        fast_ma = prices.rolling(self.fast, min_periods=self.fast).mean()
        slow_ma = prices.rolling(self.slow, min_periods=self.slow).mean()

        signal = (fast_ma > slow_ma).astype(float)
        if self.long_short:
            signal = signal * 2.0 - 1.0
        # Pas de signal tant que la moyenne longue n'est pas calculable.
        signal = signal.where(slow_ma.notna(), 0.0)

        n_assets = prices.shape[1]
        return signal / n_assets
