"""quantlab : backtesting de stratégies et optimisation de portefeuille."""

from quantlab.backtest.engine import BacktestConfig, BacktestResult, run_backtest
from quantlab.metrics.performance import summary_stats
from quantlab.strategies import Momentum, MovingAverageCrossover, Value

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "Momentum",
    "MovingAverageCrossover",
    "Value",
    "run_backtest",
    "summary_stats",
]
__version__ = "0.1.0"
