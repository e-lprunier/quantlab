"""Paramètres de marché d'une action pour le pricer (Yahoo Finance, à la demande)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Underlying:
    ticker: str
    name: str
    currency: str
    spot: float
    hist_vol: float  # volatilité historique annualisée sur 1 an
    div_yield: float  # dividendes des 12 derniers mois / cours
    as_of: str


def historical_vol(close: pd.Series, window: int = 252) -> float:
    r = np.log(close.dropna()).diff().dropna().iloc[-window:]
    if len(r) < 20:
        raise ValueError("Historique trop court pour estimer la volatilité.")
    return float(r.std(ddof=1) * math.sqrt(252))


def fetch_underlying(ticker: str, ticker_factory: Callable | None = None) -> Underlying:
    if ticker_factory is None:
        import yfinance as yf

        ticker_factory = yf.Ticker
    t = ticker_factory(ticker)
    try:
        hist = t.history(period="1y", auto_adjust=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{ticker} : Yahoo Finance injoignable ({exc})") from exc
    if hist is None or hist.empty or "Close" not in hist:
        raise ValueError(f"{ticker} : aucun cours trouvé (ticker invalide ?)")
    close = hist["Close"].dropna()
    spot = float(close.iloc[-1])
    divs = hist["Dividends"] if "Dividends" in hist else pd.Series(dtype=float)
    last_year = divs[divs.index >= close.index[-1] - pd.Timedelta(days=365)] if len(divs) else divs
    div_yield = float(last_year.sum()) / spot if spot > 0 and len(last_year) else 0.0
    try:
        info = t.info or {}
    except Exception:  # noqa: BLE001
        info = {}
    return Underlying(
        ticker=ticker.upper(),
        name=info.get("longName") or info.get("shortName") or ticker.upper(),
        currency=info.get("currency", ""),
        spot=spot,
        hist_vol=historical_vol(close),
        div_yield=min(max(div_yield, 0.0), 0.5),
        as_of=str(close.index[-1].date()),
    )
