"""Scanner d'opportunités : méthode Buffett + tendance sur un univers d'actions (ex. PEA)."""

from quantlab.opportunities.screener import (
    Category,
    Opportunity,
    TrendSignals,
    buy_price,
    classify,
    fetch_all,
    fetch_closes,
    screen,
    trend_signals,
)
from quantlab.opportunities.universes import UNIVERSES

__all__ = [
    "UNIVERSES",
    "Category",
    "Opportunity",
    "TrendSignals",
    "buy_price",
    "classify",
    "fetch_all",
    "fetch_closes",
    "screen",
    "trend_signals",
]
