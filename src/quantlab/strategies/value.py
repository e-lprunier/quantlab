"""Stratégie value à partir d'un score fondamental fourni par l'utilisateur."""

from __future__ import annotations

import pandas as pd

from quantlab.strategies.base import Strategy
from quantlab.strategies.ranking import quantile_weights


class Value(Strategy):
    """Achète les actifs les moins chers selon un score fondamental.

    `scores` : DataFrame (dates x actifs) où une valeur élevée signifie « bon marché »
    (ex. earnings yield = bénéfice / prix, book-to-price, FCF yield). Il est fourni à la
    fréquence de publication (trimestrielle...) et propagé vers l'avant (forward fill).

    `publication_lag` : nombre de jours de bourse entre la date de référence d'un score et
    sa disponibilité réelle. Utiliser des données *point-in-time* est indispensable :
    des fondamentaux rétroactivement corrigés créent un look-ahead bias.
    """

    def __init__(
        self,
        scores: pd.DataFrame,
        publication_lag: int = 63,
        quantile: float = 0.3,
        long_short: bool = False,
    ):
        if publication_lag < 0:
            raise ValueError("publication_lag doit être >= 0")
        self.scores = scores.sort_index()
        self.publication_lag = publication_lag
        self.quantile = quantile
        self.long_short = long_short

    def score(self, prices: pd.DataFrame) -> pd.DataFrame:
        aligned = self.scores.reindex(columns=prices.columns)
        # On étend sur le calendrier de prix, puis on décale du délai de publication.
        union = aligned.index.union(prices.index)
        daily = aligned.reindex(union).ffill().reindex(prices.index)
        return daily.shift(self.publication_lag)

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        return quantile_weights(self.score(prices), self.quantile, self.long_short)
