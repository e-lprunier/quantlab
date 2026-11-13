"""Données fondamentales Yahoo Finance, récupérées à la demande (via yfinance)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from quantlab.buffett.analysis import Fundamentals


class DataUnavailable(RuntimeError):
    """Les données demandées n'ont pas pu être récupérées."""


def search_companies(
    query: str, limit: int = 8, search_factory: Callable | None = None
) -> list[dict]:
    """Cherche des actions par nom ou ticker. Renvoie [{symbol, name, exchange}]."""
    query = query.strip()
    if not query:
        return []
    if search_factory is None:
        import yfinance as yf

        search_factory = yf.Search
    try:
        quotes = search_factory(query, max_results=limit).quotes
    except Exception as exc:
        raise DataUnavailable(f"Recherche impossible : {exc}") from exc
    out = []
    for q in quotes:
        if q.get("quoteType") not in (None, "EQUITY"):
            continue
        out.append(
            {
                "symbol": q.get("symbol", ""),
                "name": q.get("longname") or q.get("shortname") or q.get("symbol", ""),
                "exchange": q.get("exchDisp") or q.get("exchange") or "",
            }
        )
    return out


def _row(df: pd.DataFrame | None, names: list[str]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for n in names:
        if n in df.index:
            return df.loc[n].dropna().sort_index()
    return None


def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def _fx_rate(src: str, dst: str, ticker_factory: Callable) -> float:
    """Taux 1 `src` = x `dst` (via Yahoo, ex. EURUSD=X). NaN si indisponible."""
    if not src or not dst or src == dst:
        return 1.0
    try:
        hist = ticker_factory(f"{src}{dst}=X").history(period="5d")
        return float(hist["Close"].dropna().iloc[-1])
    except Exception:  # noqa: BLE001
        return math.nan


def fetch_fundamentals(ticker: str, ticker_factory: Callable | None = None) -> Fundamentals:
    """Télécharge états financiers + prix. Lève DataUnavailable si inexploitable."""
    if ticker_factory is None:
        import yfinance as yf

        ticker_factory = yf.Ticker
    t = ticker_factory(ticker)
    try:
        info = t.info or {}
        inc, cf, bs = t.income_stmt, t.cashflow, t.balance_sheet
    except Exception as exc:
        raise DataUnavailable(f"{ticker} : Yahoo Finance injoignable ({exc})") from exc

    ni = _row(inc, ["Net Income", "Net Income Common Stockholders"])
    fcf = _row(cf, ["Free Cash Flow"])
    if ni is None or fcf is None:
        raise DataUnavailable(f"{ticker} : états financiers indisponibles (ticker invalide ?)")

    ebit = _row(inc, ["EBIT", "Operating Income"])
    intr = _row(inc, ["Interest Expense", "Interest Expense Non Operating"])

    idx = ni.index.union(fcf.index).sort_values()

    def align(s: pd.Series | None) -> list[float]:
        if s is None:
            return [math.nan] * len(idx)
        return [_num(s.get(d, np.nan)) for d in idx]

    last = bs.columns.max() if bs is not None and not bs.empty else None

    def bs_val(names: list[str]) -> float:
        if last is None:
            return math.nan
        for n in names:
            if n in bs.index and not pd.isna(bs.loc[n, last]):
                return _num(bs.loc[n, last])
        return math.nan

    equity = bs_val(["Stockholders Equity", "Common Stock Equity"])
    debt = bs_val(["Total Debt"])
    cash = bs_val(["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
    net_debt = (0.0 if math.isnan(debt) else debt) - (0.0 if math.isnan(cash) else cash)

    price = _num(info.get("currentPrice") or info.get("regularMarketPrice"))
    market_cap = _num(info.get("marketCap"))
    shares = _num(info.get("sharesOutstanding"))
    if math.isnan(shares) and not math.isnan(market_cap) and price > 0:
        shares = market_cap / price
    if math.isnan(price) or math.isnan(market_cap) or math.isnan(shares):
        raise DataUnavailable(f"{ticker} : prix ou capitalisation indisponibles")

    # Devise des états financiers vs devise de cotation (ADR, cotations croisées...).
    price_ccy, fin_ccy = (
        info.get("currency", ""),
        info.get("financialCurrency", "") or info.get("currency", ""),
    )
    fx_note = ""
    if price_ccy and fin_ccy and price_ccy != fin_ccy:
        rate = _fx_rate(price_ccy, fin_ccy, ticker_factory)
        if math.isnan(rate):
            fx_note = (
                f"Cours en {price_ccy} mais comptes en {fin_ccy} : conversion indisponible, "
                "valeur par action non comparable au cours."
            )
        else:
            price *= rate
            market_cap *= rate
            fx_note = f"Cours converti de {price_ccy} en {fin_ccy} (taux {rate:.4f})."
        price_ccy = fin_ccy

    return Fundamentals(
        ticker=ticker,
        name=info.get("longName") or info.get("shortName") or ticker,
        years=[d.year for d in idx],
        net_income=align(ni),
        free_cash_flow=align(fcf),
        ebit=align(ebit),
        interest_expense=[abs(x) if not math.isnan(x) else x for x in align(intr)],
        total_equity=equity,
        net_debt=net_debt,
        market_cap=market_cap,
        shares=shares,
        price=price,
        currency=price_ccy or fin_ccy,
        sector=info.get("sector", "") or "",
        fx_note=fx_note,
        website=info.get("website", "") or "",
        revenue=align(_row(inc, ["Total Revenue", "Operating Revenue"])),
        gross_profit=align(_row(inc, ["Gross Profit"])),
        operating_cash_flow=align(
            _row(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        ),
        total_assets=align(_row(bs, ["Total Assets"])),
        current_assets=align(_row(bs, ["Current Assets"])),
        current_liabilities=align(_row(bs, ["Current Liabilities"])),
        long_term_debt=align(
            _row(bs, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"])
        ),
        shares_issued=align(_row(bs, ["Ordinary Shares Number", "Share Issued"])),
        retained_earnings=bs_val(["Retained Earnings"]),
        total_liabilities=bs_val(["Total Liabilities Net Minority Interest", "Total Liabilities"]),
    )
