"""Équi-pondération : benchmark naïf (1/N) rebalancé selon le calendrier du moteur."""

from __future__ import annotations

import pandas as pd

from quantlab.strategies.base import Strategy


class EqualWeight(Strategy):
    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(1.0 / prices.shape[1], index=prices.index, columns=prices.columns)
