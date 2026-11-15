"""Bonnes affaires du jour : Buffett + technique + scénarios + backtest + risque + actualités."""

from quantlab.deals.engine import WEIGHTS, Deal, DealsResult, build_deals
from quantlab.deals.mailer import (
    APIConfig,
    MailError,
    SMTPConfig,
    render_html,
    render_text,
    select_deals,
    send_daily_email,
)
from quantlab.deals.news import NewsSummary, fetch_news

__all__ = [
    "WEIGHTS",
    "APIConfig",
    "Deal",
    "DealsResult",
    "MailError",
    "NewsSummary",
    "SMTPConfig",
    "build_deals",
    "fetch_news",
    "render_html",
    "render_text",
    "select_deals",
    "send_daily_email",
]
