"""Moteur de backtest vectorisé, sans look-ahead, avec coûts de transaction."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quantlab.metrics.performance import summary_stats
from quantlab.strategies.base import Strategy


@dataclass(frozen=True)
class BacktestConfig:
    """Paramètres d'exécution du backtest.

    commission_bps : frais proportionnels au montant échangé (en points de base).
    slippage_bps   : impact de marché / écart achat-vente supposé (en bps).
    rebalance      : fréquence de rebalancement pandas ('D', 'W', 'ME'...). None = chaque jour.
    execution_lag  : 1 = trade à la clôture du jour du signal (minimum, évite le look-ahead) ;
                     2 = trade un jour plus tard, etc.
    periods_per_year : 252 pour des données journalières.
    """

    commission_bps: float = 5.0
    slippage_bps: float = 2.0
    rebalance: str | None = "ME"
    execution_lag: int = 1
    periods_per_year: int = 252
    risk_free_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.execution_lag < 1:
            raise ValueError("execution_lag doit être >= 1 (sinon look-ahead bias)")

    @property
    def cost_rate(self) -> float:
        return (self.commission_bps + self.slippage_bps) / 10_000.0


@dataclass
class BacktestResult:
    returns: pd.Series  # rendements nets de coûts
    gross_returns: pd.Series  # rendements avant coûts
    equity: pd.Series  # valeur du portefeuille (base 1)
    weights: pd.DataFrame  # poids effectivement détenus
    turnover: pd.Series  # somme |Δpoids| par jour
    costs: pd.Series  # coûts en fraction du capital
    config: BacktestConfig = field(repr=False)

    def stats(self) -> pd.Series:
        return summary_stats(
            self.returns,
            turnover=self.turnover,
            periods_per_year=self.config.periods_per_year,
            risk_free_rate=self.config.risk_free_rate,
        )


def _apply_rebalance_schedule(target: pd.DataFrame, rule: str | None) -> pd.DataFrame:
    """Ne conserve les nouveaux poids cibles qu'aux dates de rebalancement."""
    if rule is None:
        return target
    last_in_period = target.index.to_series().groupby(target.index.to_period(rule[0])).last()
    is_rebalance = target.index.isin(last_in_period.values)
    scheduled = target.where(pd.Series(is_rebalance, index=target.index), other=float("nan"))
    return scheduled.ffill().fillna(0.0)


def run_backtest(
    prices: pd.DataFrame,
    strategy: Strategy,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Exécute `strategy` sur `prices` (dates x actifs, prix ajustés).

    Chronologie : le signal est calculé avec les prix jusqu'à la clôture de t et
    le trade est exécuté à cette clôture ; le poids gagne donc le rendement de
    t à t+1. Avec execution_lag=2, l'exécution a lieu un jour plus tard.
    Les coûts sont prélevés sur chaque variation de poids (turnover).
    """
    config = config or BacktestConfig()
    prices = prices.sort_index().astype(float)

    target = strategy.target_weights(prices).reindex(prices.index).fillna(0.0)
    target = _apply_rebalance_schedule(target, config.rebalance)

    # Décalage d'exécution : aucune information future n'est utilisée.
    weights = target.shift(config.execution_lag).fillna(0.0)

    asset_returns = prices.pct_change().fillna(0.0)
    gross = (weights * asset_returns).sum(axis=1)

    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()  # coût d'entrée initial
    costs = turnover * config.cost_rate

    net = gross - costs
    equity = (1.0 + net).cumprod()

    return BacktestResult(
        returns=net.rename("net_returns"),
        gross_returns=gross.rename("gross_returns"),
        equity=equity.rename("equity"),
        weights=weights,
        turnover=turnover.rename("turnover"),
        costs=costs.rename("costs"),
        config=config,
    )
