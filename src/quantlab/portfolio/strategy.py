"""Stratégie qui ré-optimise périodiquement le portefeuille sur une fenêtre glissante."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from quantlab.portfolio.black_litterman import View, black_litterman_weights
from quantlab.portfolio.covariance import ledoit_wolf, sample_covariance
from quantlab.portfolio.optimizers import max_sharpe, min_variance, risk_parity
from quantlab.strategies.base import Strategy

METHODS = ("min_variance", "max_sharpe", "risk_parity", "equal_weight")


class BlackLittermanPortfolio(Strategy):
    """Black-Litterman ré-estimé sur fenêtre glissante.

    `views_fn(window)` reçoit les rendements journaliers jusqu'à la date courante (pas
    d'information future) et renvoie une liste de vues (annualisées). Sans vue, on retrouve
    les poids de marché. `market_weights` vaut par défaut l'équi-pondération, un proxy
    à remplacer par de vraies capitalisations quand elles sont disponibles.
    """

    def __init__(
        self,
        views_fn: Callable[[pd.DataFrame], list[View]],
        market_weights: pd.Series | None = None,
        lookback: int = 252,
        step: int = 21,
        tau: float = 0.05,
        risk_aversion: float = 2.5,
        shrinkage: bool = True,
        max_weight: float | None = None,
        periods_per_year: int = 252,
    ):
        if lookback < 30:
            raise ValueError("lookback trop court pour estimer une covariance")
        self.views_fn = views_fn
        self.market_weights = market_weights
        self.lookback = lookback
        self.step = step
        self.tau = tau
        self.risk_aversion = risk_aversion
        self.shrinkage = shrinkage
        self.max_weight = max_weight
        self.periods_per_year = periods_per_year

    def _weights_for_window(self, window: pd.DataFrame) -> pd.Series:
        cov = ledoit_wolf(window)[0] if self.shrinkage else sample_covariance(window)
        cov = cov * self.periods_per_year
        if self.market_weights is None:
            mkt = pd.Series(1.0 / window.shape[1], index=window.columns)
        else:
            mkt = self.market_weights.reindex(window.columns).fillna(0.0)
            mkt = mkt / mkt.sum()
        return black_litterman_weights(
            cov,
            mkt,
            self.views_fn(window),
            tau=self.tau,
            risk_aversion=self.risk_aversion,
            max_weight=self.max_weight,
        )

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        returns = prices.pct_change()
        out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        for t in range(self.lookback, len(prices), self.step):
            window = returns.iloc[t - self.lookback + 1 : t + 1].dropna(axis=1, how="any")
            if window.shape[1] == 0:
                continue
            out.loc[prices.index[t], window.columns] = self._weights_for_window(window).to_numpy()
        return out.ffill().fillna(0.0)


class OptimizedPortfolio(Strategy):
    """Poids calculés par un optimiseur sur les `lookback` derniers rendements.

    Tous les `step` jours, l'optimiseur n'utilise que les données jusqu'à la clôture
    du jour courant ; les poids sont ensuite maintenus jusqu'à la prochaine ré-optimisation.
    """

    def __init__(
        self,
        method: str = "min_variance",
        lookback: int = 252,
        step: int = 21,
        shrinkage: bool = True,
        max_weight: float | None = None,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252,
    ):
        if method not in METHODS:
            raise ValueError(f"method doit être parmi {METHODS}")
        if lookback < 30:
            raise ValueError("lookback trop court pour estimer une covariance")
        self.method = method
        self.lookback = lookback
        self.step = step
        self.shrinkage = shrinkage
        self.max_weight = max_weight
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year

    def _weights_for_window(self, window: pd.DataFrame) -> pd.Series:
        if self.method == "equal_weight":
            return pd.Series(1.0 / window.shape[1], index=window.columns)
        cov = ledoit_wolf(window)[0] if self.shrinkage else sample_covariance(window)
        cov = cov * self.periods_per_year
        if self.method == "min_variance":
            return min_variance(cov, max_weight=self.max_weight)
        if self.method == "risk_parity":
            return risk_parity(cov)
        mu = window.mean() * self.periods_per_year
        return max_sharpe(mu, cov, self.risk_free_rate, max_weight=self.max_weight)

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        returns = prices.pct_change()
        out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        for t in range(self.lookback, len(prices), self.step):
            window = returns.iloc[t - self.lookback + 1 : t + 1].dropna(axis=1, how="any")
            if window.shape[1] == 0:
                continue
            out.loc[prices.index[t], window.columns] = self._weights_for_window(window).to_numpy()
        return out.ffill().fillna(0.0)
