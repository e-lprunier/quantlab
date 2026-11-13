"""Scanner d'opportunités.

Pour chaque action : méthode Buffett (3 tests + vraie valeur), puis un « prix d'achat max »
= vraie valeur x (1 - marge de sécurité). Un signal de tendance (cours vs moyenne 200 jours)
aide à ne pas acheter un couteau qui tombe.

Catégories :
- OPPORTUNITÉ : tests OK et cours <= prix d'achat max ;
- À SURVEILLER : tests OK, cours entre le prix d'achat max et la vraie valeur ;
- TROP CHÈRE : tests OK mais cours au-dessus de la vraie valeur ;
- ÉCARTÉE : un test raté ou valeur nulle/négative ;
- NON APPLICABLE : banques et assurances.

Outil de tri pour savoir quoi étudier, pas un conseil en investissement.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np
import pandas as pd

from quantlab.buffett import DCFParams, Fundamentals, Report, Status, analyze


class Category(str, Enum):
    OPPORTUNITY = "OPPORTUNITÉ"
    WATCH = "À SURVEILLER"
    EXPENSIVE = "TROP CHÈRE"
    REJECTED = "ÉCARTÉE"
    NOT_APPLICABLE = "NON APPLICABLE"


@dataclass(frozen=True)
class TrendSignals:
    above_ma200: bool | None  # cours au-dessus de sa moyenne 200 jours ?
    momentum_6m: float  # performance sur ~6 mois
    from_high_52w: float  # écart au plus haut sur 1 an (négatif)


@dataclass
class Opportunity:
    ticker: str
    name: str
    currency: str
    category: Category
    price: float
    buy_price: float
    intrinsic_value: float
    upside: float  # (valeur - cours) / cours
    score: int
    reason: str
    trend: TrendSignals | None
    data_gaps: bool


def buy_price(intrinsic_value: float, margin: float) -> float:
    """Prix maximum pour garder `margin` de marge de sécurité sous la vraie valeur."""
    if intrinsic_value is None or math.isnan(intrinsic_value) or intrinsic_value <= 0:
        return math.nan
    return intrinsic_value * (1.0 - margin)


def trend_signals(close: pd.Series) -> TrendSignals | None:
    """Signaux simples sur un historique de cours quotidien (~1 an)."""
    c = close.dropna()
    if len(c) < 130:
        return None
    last = float(c.iloc[-1])
    above = bool(last > c.iloc[-200:].mean()) if len(c) >= 200 else None
    mom = last / float(c.iloc[-126]) - 1.0
    high = last / float(c.iloc[-252:].max()) - 1.0
    return TrendSignals(above_ma200=above, momentum_6m=mom, from_high_52w=high)


def classify(
    report: Report,
    margin: float = 0.30,
    trend: TrendSignals | None = None,
) -> Opportunity:
    bp = buy_price(report.intrinsic_value, margin)
    iv = report.intrinsic_value
    upside = (iv - report.price) / report.price if report.price > 0 and iv and iv > 0 else math.nan
    gaps = any(t.status == Status.NA for t in report.tests)

    if report.decision == "NON APPLICABLE":
        cat, reason = Category.NOT_APPLICABLE, "Banque / assurance : méthode non applicable"
    elif any(t.status == Status.FAIL for t in report.tests):
        failed = ", ".join(t.name for t in report.tests if t.status == Status.FAIL)
        cat, reason = Category.REJECTED, f"Test(s) raté(s) : {failed}"
    elif math.isnan(iv) or iv <= 0:
        cat, reason = Category.REJECTED, "Valeur Buffett nulle ou négative"
    elif report.price <= bp:
        cat, reason = (
            Category.OPPORTUNITY,
            f"Cours sous le prix d'achat max ({margin:.0%} de marge)",
        )
    elif report.price <= iv:
        cat, reason = Category.WATCH, "Sous la vraie valeur mais marge de sécurité insuffisante"
    else:
        cat, reason = Category.EXPENSIVE, "Cours au-dessus de la vraie valeur"

    warned = [t.name for t in report.tests if t.status == Status.WARN]
    if warned and cat in (Category.OPPORTUNITY, Category.WATCH):
        reason += f" · à surveiller : {', '.join(warned)}"
    if trend is not None and trend.above_ma200 is False and cat == Category.OPPORTUNITY:
        reason += " · tendance baissière (sous la moyenne 200 j)"

    return Opportunity(
        ticker=report.ticker,
        name=report.name,
        currency=report.currency,
        category=cat,
        price=report.price,
        buy_price=bp,
        intrinsic_value=iv,
        upside=upside,
        score=report.score,
        reason=reason,
        trend=trend,
        data_gaps=gaps,
    )


def fetch_all(
    tickers: list[str],
    fetch: Callable[[str], Fundamentals],
    max_workers: int = 6,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, Fundamentals], dict[str, str]]:
    """Télécharge les fondamentaux en parallèle ; une erreur n'arrête pas le scan."""
    ok: dict[str, Fundamentals] = {}
    errors: dict[str, str] = {}

    def one(t: str):
        try:
            return t, fetch(t), None
        except Exception as exc:  # noqa: BLE001
            return t, None, str(exc)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, (t, f, err) in enumerate(pool.map(one, tickers), start=1):
            if err is None:
                ok[t] = f
            else:
                errors[t] = err
            if on_progress:
                on_progress(i, len(tickers))
    return ok, errors


def screen(
    fundamentals: dict[str, Fundamentals],
    closes: pd.DataFrame | None = None,
    margin: float = 0.30,
    dcf: DCFParams | None = None,
) -> list[Opportunity]:
    """Analyse + classement. Tri : catégorie, puis potentiel décroissant."""
    order = list(Category)
    out = []
    for t, f in fundamentals.items():
        trend = None
        if closes is not None and t in closes.columns:
            trend = trend_signals(closes[t])
        out.append(classify(analyze(f, dcf), margin, trend))
    out.sort(
        key=lambda o: (order.index(o.category), -(o.upside if not np.isnan(o.upside) else -9e9))
    )
    return out


def fetch_closes(tickers: list[str], period: str = "1y") -> pd.DataFrame:
    """Cours de clôture ajustés (une colonne par ticker, trous conservés)."""
    import yfinance as yf

    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False, threads=True)
    closes = raw["Close"]
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(tickers[0])
    return closes.dropna(how="all")
