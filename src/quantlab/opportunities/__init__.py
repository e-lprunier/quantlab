"""Scanner d'opportunités : méthode Buffett + analyse technique sur un univers (ex. PEA)."""

from quantlab.opportunities.screener import (
    Category,
    Opportunity,
    buy_price,
    classify,
    fetch_all,
    fetch_ohlcv,
    global_score,
    screen,
    tech_for,
)
from quantlab.opportunities.universes import UNIVERSES

__all__ = [
    "UNIVERSES",
    "Category",
    "Opportunity",
    "buy_price",
    "classify",
    "fetch_all",
    "fetch_ohlcv",
    "global_score",
    "screen",
    "tech_for",
]
