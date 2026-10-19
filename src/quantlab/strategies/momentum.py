"""Momentum en coupe transversale (12-1 par défaut)."""

from __future__ import annotations

import pandas as pd

from quantlab.strategies.base import Strategy
from quantlab.strategies.ranking import quantile_weights


class Momentum(Strategy):
    """Achète les actifs ayant le mieux performé sur `lookback` jours,
    en ignorant les `skip` derniers jours (effet de retour à court terme).

    Par défaut 252 jours / 21 jours, soit le classique « 12-1 mois » de Jegadeesh & Titman.
    """

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        quantile: float = 0.3,
        long_short: bool = False,
    ):
        if skip >= lookback:
            raise ValueError("skip doit être strictement inférieur à lookback")
        self.lookback = lookback
        self.skip = skip
        self.quantile = quantile
        self.long_short = long_short

    def score(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Rendement entre t-lookback et t-skip (information passée uniquement)."""
        return prices.shift(self.skip) / prices.shift(self.lookback) - 1.0

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        return quantile_weights(self.score(prices), self.quantile, self.long_short)
