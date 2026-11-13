"""Valorisation par les multiples : comparables boursiers et transactions précédentes."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from quantlab.valuation.financials import CompanyFinancials

# Bornes au-delà desquelles un multiple est jugé aberrant (pertes, données erronées).
BOUNDS = {"VE/EBITDA": (0.5, 60.0), "VE/CA": (0.05, 30.0), "PER": (1.0, 100.0)}


@dataclass(frozen=True)
class Peer:
    ticker: str
    name: str
    country: str
    currency: str
    market_cap: float
    enterprise_value: float
    ev_ebitda: float
    ev_sales: float
    pe: float
    beta: float


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def fetch_peer(ticker: str, ticker_factory: Callable | None = None) -> Peer:
    if ticker_factory is None:
        import yfinance as yf

        ticker_factory = yf.Ticker
    info = ticker_factory(ticker).info or {}
    if not info or (info.get("marketCap") is None and info.get("enterpriseValue") is None):
        raise ValueError(f"{ticker} : données indisponibles")
    ev = _num(info.get("enterpriseValue"))
    ebitda, revenue = _num(info.get("ebitda")), _num(info.get("totalRevenue"))
    ev_ebitda = _num(info.get("enterpriseToEbitda"))
    if math.isnan(ev_ebitda) and ebitda > 0:
        ev_ebitda = ev / ebitda
    ev_sales = _num(info.get("enterpriseToRevenue"))
    if math.isnan(ev_sales) and revenue > 0:
        ev_sales = ev / revenue
    return Peer(
        ticker=ticker.upper(),
        name=info.get("shortName") or info.get("longName") or ticker,
        country=info.get("country", "") or "",
        currency=info.get("currency", "") or "",
        market_cap=_num(info.get("marketCap")),
        enterprise_value=ev,
        ev_ebitda=ev_ebitda,
        ev_sales=ev_sales,
        pe=_num(info.get("trailingPE")),
        beta=_num(info.get("beta")),
    )


def fetch_peers(
    tickers: list[str], fetch: Callable[[str], Peer] = fetch_peer, max_workers: int = 6
) -> tuple[list[Peer], dict[str, str]]:
    ok, errors = [], {}

    def one(t):
        try:
            return fetch(t), None
        except Exception as exc:  # noqa: BLE001
            return t, str(exc)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for t, (res, err) in zip(tickers, pool.map(one, tickers)):
            if err is None:
                ok.append(res)
            else:
                errors[t] = err
    return ok, errors


def suggest_peers(industry_key: str, exclude: str = "", limit: int = 10) -> list[str]:
    """Grandes entreprises du même secteur selon Yahoo Finance (à compléter à la main)."""
    if not industry_key:
        return []
    try:
        import yfinance as yf

        top = yf.Industry(industry_key).top_companies
    except Exception:  # noqa: BLE001
        return []
    if top is None or len(top) == 0:
        return []
    syms = [s for s in list(top.index) if str(s).upper() != exclude.upper()]
    return syms[:limit]


def peers_frame(peers: list[Peer]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Ticker": p.ticker,
                "Entreprise": p.name,
                "Pays": p.country,
                "Capitalisation (M)": p.market_cap / 1e6,
                "VE (M)": p.enterprise_value / 1e6,
                "VE/EBITDA": p.ev_ebitda,
                "VE/CA": p.ev_sales,
                "PER": p.pe,
                "Bêta": p.beta,
            }
            for p in peers
        ]
    )


def clean(values: list[float], metric: str) -> np.ndarray:
    lo, hi = BOUNDS[metric]
    arr = np.array([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    return arr[(arr >= lo) & (arr <= hi)]


@dataclass(frozen=True)
class MultipleRange:
    metric: str
    n: int
    q1: float
    median: float
    q3: float
    target_metric: float  # EBITDA, CA ou résultat net de la cible
    ev_low: float
    ev_mid: float
    ev_high: float


def implied_ranges(
    fin: CompanyFinancials, multiples: dict[str, list[float]], min_count: int = 2
) -> list[MultipleRange]:
    """Valeur d'entreprise implicite (Q1, médiane, Q3) pour chaque multiple disponible.

    Le PER donne une valeur des fonds propres, convertie en VE (+ dette nette + minoritaires).
    """
    target = {
        "VE/EBITDA": fin.last("ebitda"),
        "VE/CA": fin.last("revenue"),
        "PER": fin.last("net_income"),
    }
    out = []
    for metric, values in multiples.items():
        arr = clean(values, metric)
        base = target.get(metric, math.nan)
        if len(arr) < min_count or math.isnan(base) or base <= 0:
            continue
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        adj = fin.net_debt + fin.minorities if metric == "PER" else 0.0
        out.append(
            MultipleRange(
                metric,
                len(arr),
                float(q1),
                float(med),
                float(q3),
                base,
                q1 * base + adj,
                med * base + adj,
                q3 * base + adj,
            )
        )
    return out


def peer_multiples(peers: list[Peer]) -> dict[str, list[float]]:
    return {
        "VE/EBITDA": [p.ev_ebitda for p in peers],
        "VE/CA": [p.ev_sales for p in peers],
        "PER": [p.pe for p in peers],
    }


def median_beta(peers: list[Peer]) -> float:
    b = [p.beta for p in peers if not math.isnan(p.beta) and 0.2 < p.beta < 3]
    return float(np.median(b)) if b else math.nan


def transactions_template() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Cible": ["", "", ""],
            "Acquéreur": ["", "", ""],
            "Année": [None, None, None],
            "VE/EBITDA": [None, None, None],
            "VE/CA": [None, None, None],
        }
    )


def transaction_multiples(table: pd.DataFrame) -> dict[str, list[float]]:
    out = {}
    for col in ("VE/EBITDA", "VE/CA"):
        if col in table:
            out[col] = [float(v) for v in pd.to_numeric(table[col], errors="coerce").dropna()]
    return out
