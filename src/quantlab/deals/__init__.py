"""Bonnes affaires du jour : Buffett + technique + scénarios + backtest + risque + actualités."""

from quantlab.deals.engine import WEIGHTS, Deal, DealsResult, build_deals
from quantlab.deals.news import NewsSummary, fetch_news

__all__ = ["WEIGHTS", "Deal", "DealsResult", "NewsSummary", "build_deals", "fetch_news"]
