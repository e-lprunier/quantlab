"""Interface commune des stratégies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    """Une stratégie transforme des prix en poids cibles.

    `target_weights` renvoie, pour chaque date t, les poids souhaités calculés
    **uniquement avec l'information disponible à la clôture de t**. Le moteur de
    backtest se charge de décaler l'exécution à t+1 (aucun look-ahead).
    """

    @abstractmethod
    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """prices : DataFrame (dates x actifs) de prix ajustés.

        Retourne un DataFrame de même forme avec les poids cibles
        (somme des |poids| <= 1 pour un portefeuille sans levier).
        """
