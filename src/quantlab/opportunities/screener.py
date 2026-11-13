"""Scanner d'opportunités : fondamentaux (méthode Buffett) + analyse technique.

Fondamentaux = « quoi acheter » : 3 tests + vraie valeur, et un prix d'achat max
= vraie valeur x (1 - marge de sécurité).
Technique = « quand acheter » : tendance, momentum, timing (RSI, Bollinger, stochastique), volume.

Qualité = Piotroski (santé financière qui s'améliore) ; Altman (risque de faillite) n'alerte
que s'il confirme un Piotroski faible.
Score global = poids x (70 % Buffett + 30 % qualité) + (1 - poids) x score technique.

Catégories (décidées par les fondamentaux, qui restent le filtre principal) :
- OPPORTUNITÉ : tests OK et cours <= prix d'achat max ;
- À SURVEILLER : tests OK, cours entre le prix d'achat max et la vraie valeur ;
- TROP CHÈRE : tests OK mais cours au-dessus de la vraie valeur ;
- ÉCARTÉE : un test raté, valeur nulle/négative, ou Piotroski <= 2/9 ;
- NON APPLICABLE : banques et assurances (seul le score technique est calculé).

Outil de tri pour savoir quoi étudier, pas un conseil en investissement.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import pandas as pd

from quantlab.buffett import DCFParams, Fundamentals, Report, Status, analyze
from quantlab.indicators import TechnicalReport, technical_report
from quantlab.quality import QualityReport, quality_report

PIOTROSKI_REJECT = 2  # F-score <= 2/9 : santé financière en nette dégradation


class Category(str, Enum):
    OPPORTUNITY = "OPPORTUNITÉ"
    WATCH = "À SURVEILLER"
    EXPENSIVE = "TROP CHÈRE"
    REJECTED = "ÉCARTÉE"
    NOT_APPLICABLE = "NON APPLICABLE"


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
    fundamental_score: int | None
    tech: TechnicalReport | None
    global_score: float
    reason: str
    data_gaps: bool
    quality: QualityReport | None = None

    @property
    def tech_score(self) -> int | None:
        return None if self.tech is None else self.tech.score


def buy_price(intrinsic_value: float, margin: float) -> float:
    """Prix maximum pour garder `margin` de marge de sécurité sous la vraie valeur."""
    if intrinsic_value is None or math.isnan(intrinsic_value) or intrinsic_value <= 0:
        return math.nan
    return intrinsic_value * (1.0 - margin)


def global_score(fundamental: float | None, tech: int | None, weight: float) -> float:
    """Moyenne pondérée ; si une partie manque, l'autre seule (NaN si les deux manquent)."""
    if fundamental is None and tech is None:
        return math.nan
    if fundamental is None:
        return float(tech)
    if tech is None:
        return float(fundamental)
    return weight * fundamental + (1 - weight) * tech


def fundamental_part(buffett: int | None, quality: QualityReport | None) -> float | None:
    """Partie fondamentale du score : 70 % Buffett, 30 % qualité (Piotroski + Altman)."""
    if buffett is None:
        return None
    return float(buffett) if quality is None else 0.7 * buffett + 0.3 * quality.score


def classify(
    report: Report,
    margin: float = 0.30,
    tech: TechnicalReport | None = None,
    weight: float = 0.6,
    quality: QualityReport | None = None,
) -> Opportunity:
    bp = buy_price(report.intrinsic_value, margin)
    iv = report.intrinsic_value
    upside = (iv - report.price) / report.price if report.price > 0 and iv and iv > 0 else math.nan
    gaps = any(t.status == Status.NA for t in report.tests)
    fund = None if report.decision == "NON APPLICABLE" else report.score

    if fund is None:
        cat, reason = Category.NOT_APPLICABLE, "Banque / assurance : seul le score technique compte"
    elif any(t.status == Status.FAIL for t in report.tests):
        failed = ", ".join(t.name for t in report.tests if t.status == Status.FAIL)
        cat, reason = Category.REJECTED, f"Test(s) raté(s) : {failed}"
    elif (
        quality is not None
        and quality.piotroski.score is not None
        and quality.piotroski.score <= PIOTROSKI_REJECT
    ):
        cat = Category.REJECTED
        reason = f"Santé financière en nette dégradation (Piotroski {quality.piotroski.score}/9)"
    elif math.isnan(iv) or iv <= 0:
        cat, reason = Category.REJECTED, "Valeur Buffett nulle ou négative"
    elif report.price <= bp:
        cat, reason = (
            Category.OPPORTUNITY,
            f"Cours sous le prix d'achat max ({margin:.0%} de marge)",
        )
    elif report.price <= iv:
        cat, reason = Category.WATCH, "Sous la vraie valeur, marge de sécurité insuffisante"
    else:
        cat, reason = Category.EXPENSIVE, "Cours au-dessus de la vraie valeur"

    warned = [t.name for t in report.tests if t.status == Status.WARN]
    if warned and cat in (Category.OPPORTUNITY, Category.WATCH):
        reason += f" · à surveiller : {', '.join(warned)}"
    if tech is not None and not tech.above_ma200 and cat == Category.OPPORTUNITY:
        reason += " · tendance baissière (sous la moyenne 200 j)"
    if (
        quality is not None
        and quality.altman_alert
        and cat in (Category.OPPORTUNITY, Category.WATCH)
    ):
        reason += " · Altman en zone de détresse et Piotroski faible"

    return Opportunity(
        ticker=report.ticker,
        name=report.name,
        currency=report.currency,
        category=cat,
        price=report.price,
        buy_price=bp,
        intrinsic_value=iv,
        upside=upside,
        fundamental_score=fund,
        tech=tech,
        global_score=global_score(
            fundamental_part(fund, quality), None if tech is None else tech.score, weight
        ),
        reason=reason,
        data_gaps=gaps,
        quality=quality,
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


def tech_for(ohlcv: dict[str, pd.DataFrame] | None, ticker: str) -> TechnicalReport | None:
    if not ohlcv or ticker not in ohlcv:
        return None
    df = ohlcv[ticker]
    return technical_report(df["Close"], df.get("High"), df.get("Low"), df.get("Volume"))


def screen(
    fundamentals: dict[str, Fundamentals],
    ohlcv: dict[str, pd.DataFrame] | None = None,
    margin: float = 0.30,
    dcf: DCFParams | None = None,
    weight: float = 0.6,
) -> list[Opportunity]:
    """Analyse + classement : catégorie, puis score global décroissant."""
    order = list(Category)
    out = [
        classify(analyze(f, dcf), margin, tech_for(ohlcv, t), weight, quality_report(f))
        for t, f in fundamentals.items()
    ]
    out.sort(
        key=lambda o: (
            order.index(o.category),
            -(o.global_score if not math.isnan(o.global_score) else -1),
        )
    )
    return out


def fetch_ohlcv(tickers: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    """Cours quotidiens (Open/High/Low/Close/Volume) par ticker, via Yahoo Finance."""
    import yfinance as yf

    raw = yf.download(
        tickers, period=period, auto_adjust=True, progress=False, threads=True, group_by="ticker"
    )
    out: dict[str, pd.DataFrame] = {}
    if isinstance(raw.columns, pd.MultiIndex):
        for t in tickers:
            if t in raw.columns.get_level_values(0):
                df = raw[t].dropna(how="all")
                if not df.empty:
                    out[t] = df
    elif not raw.empty:
        out[tickers[0]] = raw.dropna(how="all")
    return out
