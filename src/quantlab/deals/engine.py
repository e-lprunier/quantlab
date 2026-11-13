"""« Bonnes affaires du jour » : combine toutes les méthodes de quantlab.

Pour chaque action de l'univers (éligible PEA) :
1. Méthode Buffett : 3 tests + vraie valeur + prix d'achat max (filtre principal).
1 bis. Qualité : score de Piotroski (santé qui s'améliore) ; Altman (faillite) à titre indicatif.
2. Analyse technique : tendance, momentum, MACD, RSI, Bollinger, stochastique, volume.
3. Scénarios : bootstrap par blocs des rendements de l'action -> fourchette de prix à 6 mois et
   1 an, probabilité de gain, risque de baisse de 20 %.
4. Backtest : suivre la tendance (MM 50/200) vs garder l'action, sur l'historique disponible.
5. Risque : volatilité, pire baisse, bêta vs Euro Stoxx 50, Sharpe, rendement du cash (FCF).
6. Actualités : titres Google News des 7 derniers jours et leur ton.

Score bonne affaire /100 = 35 % Buffett + 15 % qualité (Piotroski) + 20 % technique
+ 20 % scénarios + 10 % actualités.
Seules les actions qui passent les tests Buffett et se paient sous leur vraie valeur sont gardées.
Ce sont des pistes à étudier, pas des conseils en investissement.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Callable
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quantlab.backtest.engine import BacktestConfig, run_backtest
from quantlab.buffett import DCFParams, Fundamentals, analyze
from quantlab.deals.news import NewsSummary, fetch_news
from quantlab.indicators import TechnicalReport
from quantlab.metrics.performance import max_drawdown, sharpe_ratio
from quantlab.opportunities import Category, classify, fetch_all, tech_for
from quantlab.quality import QualityReport, quality_report
from quantlab.scenarios import DriftMode, simulate_equity_paths, summarize_horizon
from quantlab.strategies import EqualWeight, MovingAverageCrossover

PARIS = ZoneInfo("Europe/Paris")
BENCHMARK = "^STOXX50E"
WEIGHTS = {
    "Buffett": 0.35,
    "Qualité": 0.15,
    "Technique": 0.20,
    "Scénarios": 0.20,
    "Actualités": 0.10,
}


@dataclass
class Deal:
    ticker: str
    name: str
    sector: str
    currency: str
    logo_url: str
    category: str
    price: float
    buy_price: float
    intrinsic_value: float
    upside: float
    score: float
    components: dict[str, float]  # nom -> points /100 de chaque méthode
    signal: str
    target_6m: float
    target_1y: float
    target_1y_low: float
    target_1y_high: float
    prob_gain_1y: float
    prob_drawdown_20_1y: float
    volatility: float
    max_drawdown: float
    beta: float
    sharpe_3y: float
    fcf_yield: float
    roe: float
    rsi: float
    above_ma200: bool | None
    backtest: dict[str, float]
    reasons: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    headlines: list[dict] = field(default_factory=list)
    news_sentiment: float = 0.0
    news_available: bool = False
    tests: list[dict] = field(default_factory=list)
    piotroski: int | None = None
    piotroski_criteria: list[dict] = field(default_factory=list)
    altman_z: float = math.nan
    altman_zone: str = "n/d"
    altman_partial: bool = False


@dataclass
class DealsResult:
    date: str  # AAAA-MM-JJ (heure de Paris)
    generated_at: str
    universe_size: int
    analysed: int
    category_counts: dict[str, int]
    deals: list[Deal]
    errors: dict[str, str]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1, allow_nan=True)

    @classmethod
    def from_json(cls, text: str) -> DealsResult:
        d = json.loads(text)
        d["deals"] = [Deal(**x) for x in d["deals"]]
        return cls(**d)


# ----------------------------------------------------------------------------- briques


def logo_url(website: str) -> str:
    host = urlparse(website if "://" in website else f"https://{website}").netloc if website else ""
    host = host.removeprefix("www.")
    return f"https://www.google.com/s2/favicons?domain={host}&sz=128" if host else ""


def risk_stats(close: pd.Series, bench: pd.Series | None) -> dict[str, float]:
    r = close.pct_change().dropna()
    out = {
        "volatility": float(r.iloc[-252:].std() * np.sqrt(252)) if len(r) > 20 else math.nan,
        "max_drawdown": float(max_drawdown(r)) if len(r) > 20 else math.nan,
        "sharpe_3y": float(sharpe_ratio(r.iloc[-756:])) if len(r) > 252 else math.nan,
        "beta": math.nan,
    }
    if bench is not None:
        b = bench.pct_change().dropna()
        both = pd.concat([r, b], axis=1, join="inner").iloc[-504:]
        if len(both) > 60 and both.iloc[:, 1].var() > 0:
            out["beta"] = float(both.cov().iloc[0, 1] / both.iloc[:, 1].var())
    return out


def trend_backtest(close: pd.Series) -> dict[str, float]:
    """Suivre la tendance (MM 50/200, investi ou cash) vs garder l'action."""
    prices = close.dropna().to_frame("X")
    if len(prices) < 300:
        return {}
    cfg = BacktestConfig(rebalance=None)
    trend = run_backtest(prices, MovingAverageCrossover(50, 200), cfg)
    hold = run_backtest(prices, EqualWeight(), cfg)
    start = prices.index[200]  # comparaison à partir du moment où le signal existe
    t, h = trend.returns.loc[start:], hold.returns.loc[start:]
    return {
        "years": round(len(t) / 252, 1),
        "trend_return": float((1 + t).prod() - 1),
        "hold_return": float((1 + h).prod() - 1),
        "trend_max_drawdown": float(max_drawdown(t)),
        "hold_max_drawdown": float(max_drawdown(h)),
    }


def scenario_score(prob_gain: float, prob_dd20: float) -> float:
    if math.isnan(prob_gain):
        return 50.0
    return 70 * float(np.clip((prob_gain - 0.40) / 0.30, 0, 1)) + 30 * (1 - prob_dd20)


def news_score(news: NewsSummary) -> float:
    return 50.0 + 50.0 * news.sentiment if news.available and news.headlines else 50.0


def combine(components: dict[str, float]) -> float:
    return sum(WEIGHTS[k] * v for k, v in components.items())


def _pct(x: float, fmt: str = "+.0%") -> str:
    return format(x, fmt)


def explain(
    o,
    tech: TechnicalReport | None,
    scen: dict,
    risk: dict,
    bt: dict,
    news: NewsSummary,
    f,
    quality: QualityReport | None = None,
) -> tuple[list[str], list[str]]:
    reasons, risks = [], []
    ccy = o.currency
    reasons.append("Passe les 3 tests Buffett : bénéfices et cash positifs, dette maîtrisée.")
    if quality is not None:
        p = quality.piotroski.score
        if p is not None and p >= 7:
            reasons.append(f"Santé financière solide et en amélioration (Piotroski {p}/9).")
        elif p is not None and p <= 4:
            risks.append(
                f"Santé financière qui se dégrade sur plusieurs critères (Piotroski {p}/9)."
            )
        z = quality.altman
        if z.zone == "Sûre":
            reasons.append(f"Risque de faillite faible (Altman Z = {z.z:.1f}, zone sûre).")
        elif quality.altman_alert:
            risks.append(
                f"Altman Z = {z.z:.1f} (zone de détresse) et santé financière faible : "
                "risque financier à vérifier de près."
            )
    if o.category == Category.OPPORTUNITY:
        reasons.append(
            f"Se paie {o.price:.2f} {ccy} pour une vraie valeur estimée à {o.intrinsic_value:.2f} "
            f"{ccy} : sous le prix d'achat max ({o.buy_price:.2f} {ccy})."
        )
    else:
        reasons.append(
            f"Cours sous la vraie valeur estimée ({o.intrinsic_value:.2f} {ccy}), "
            "potentiel "
            f"{_pct(o.upside)}."
        )
        risks.append(
            f"Marge de sécurité encore faible : plus intéressant sous {o.buy_price:.2f} {ccy}."
        )
    if tech is not None:
        if tech.above_ma200:
            reasons.append("Tendance de fond haussière (cours au-dessus de sa moyenne 200 jours).")
        else:
            risks.append("Tendance baissière (sous la moyenne 200 jours) : la baisse peut durer.")
        if tech.above_ma200 and 30 <= tech.rsi < 50:
            reasons.append(
                f"Repli récent dans la tendance (RSI {tech.rsi:.0f}) : souvent un meilleur moment "
                "pour entrer."
            )
        if tech.rsi >= 70:
            risks.append(f"Surachetée à court terme (RSI {tech.rsi:.0f}) : un repli est possible.")
        if not math.isnan(tech.momentum_12_1) and tech.momentum_12_1 > 0.10:
            reasons.append(f"Momentum positif : {_pct(tech.momentum_12_1)} sur 12 mois.")
    if not math.isnan(scen.get("prob_gain", math.nan)):
        if scen["prob_gain"] >= 0.6:
            reasons.append(
                f"{scen['prob_gain']:.0%} des scénarios à 1 an finissent en gain "
                f"(médiane {_pct(scen['median'])})."
            )
        if scen["prob_dd20"] >= 0.3:
            risks.append(
                f"{scen['prob_dd20']:.0%} de risque de passer par une baisse de 20 % dans l'année."
            )
    if not math.isnan(risk.get("volatility", math.nan)) and risk["volatility"] > 0.35:
        risks.append(f"Action très volatile ({risk['volatility']:.0%} par an).")
    fcf_yield = scen.get("fcf_yield", math.nan)
    if not math.isnan(fcf_yield) and fcf_yield > 0.06:
        reasons.append(f"Génère beaucoup de cash par rapport à son prix ({fcf_yield:.1%} par an).")
    if bt:
        if bt["trend_max_drawdown"] > bt["hold_max_drawdown"] + 0.10:
            reasons.append(
                f"Backtest {bt['years']:.0f} ans : suivre la tendance aurait limité la pire baisse "
                f"({bt['trend_max_drawdown']:.0%} contre {bt['hold_max_drawdown']:.0%})."
            )
    if news.available and news.headlines:
        if news.sentiment > 0.2:
            reasons.append("Actualité récente plutôt positive.")
        elif news.sentiment < -0.2:
            risks.append("Actualité récente plutôt négative : lis les titres avant d'agir.")
    if any(t.status.value == "ATTENTION" for t in f.tests):
        risks.append("Dette à surveiller (couverture des intérêts entre 1x et 3x).")
    if o.data_gaps:
        risks.append("Certaines données financières manquent : analyse moins fiable.")
    return reasons, risks


# ----------------------------------------------------------------------------- pipeline


def build_deals(
    tickers: list[str],
    fetch_fund: Callable[[str], Fundamentals] | None = None,
    fetch_prices: Callable[[list[str]], dict[str, pd.DataFrame]] | None = None,
    fetch_news_fn: Callable[..., NewsSummary] = fetch_news,
    margin: float = 0.30,
    dcf: DCFParams | None = None,
    top_news: int = 15,
    n_paths: int = 2000,
    seed: int = 42,
    on_progress: Callable[[float, str], None] | None = None,
) -> DealsResult:
    if fetch_fund is None:
        from quantlab.buffett.provider import fetch_fundamentals as fetch_fund
    if fetch_prices is None:
        from quantlab.opportunities import fetch_ohlcv

        def fetch_prices(ts):
            return fetch_ohlcv(ts, period="5y")

    def progress(x: float, msg: str) -> None:
        if on_progress:
            on_progress(min(max(x, 0.0), 1.0), msg)

    progress(0.0, "Comptes des entreprises…")
    funds, errors = fetch_all(
        tickers, fetch_fund, on_progress=lambda i, n: progress(0.6 * i / n, f"Comptes : {i}/{n}")
    )
    progress(0.6, "Cours sur 5 ans…")
    try:
        ohlcv = fetch_prices(list(funds) + [BENCHMARK]) if funds else {}
    except Exception as exc:  # noqa: BLE001
        ohlcv, errors["cours"] = {}, str(exc)
    bench = ohlcv.get(BENCHMARK, pd.DataFrame()).get("Close")

    counts = {c.value: 0 for c in Category}
    candidates = []
    for t, f in funds.items():
        tech = tech_for(ohlcv, t)
        q = quality_report(f)
        o = classify(analyze(f, dcf), margin, tech, quality=q)
        counts[o.category.value] += 1
        if o.category in (Category.OPPORTUNITY, Category.WATCH):
            candidates.append((t, f, o, tech, q))

    progress(0.7, "Scénarios, backtests et risques…")
    pre = []
    for t, f, o, tech, q in candidates:
        close = ohlcv[t]["Close"].dropna() if t in ohlcv else pd.Series(dtype=float)
        scen = {"median": math.nan, "prob_gain": math.nan, "prob_dd20": math.nan}
        target = {"6m": math.nan, "1y": math.nan, "low": math.nan, "high": math.nan}
        if len(close) > 300:
            paths = simulate_equity_paths(
                close.pct_change().dropna().iloc[-1260:],
                252,
                n_paths,
                drift=DriftMode.HALF,
                seed=seed,
            )
            s1, s6 = summarize_horizon(paths, 252), summarize_horizon(paths, 126)
            scen = {
                "median": s1.p50,
                "prob_gain": 1 - s1.prob_loss,
                "prob_dd20": s1.prob_drawdown_20,
            }
            target = {
                "6m": o.price * (1 + s6.p50),
                "1y": o.price * (1 + s1.p50),
                "low": o.price * (1 + s1.p10),
                "high": o.price * (1 + s1.p90),
            }
        fcf = [x for x in f.free_cash_flow if not math.isnan(x)]
        scen["fcf_yield"] = fcf[-1] / f.market_cap if fcf and f.market_cap > 0 else math.nan
        ni = [x for x in f.net_income if not math.isnan(x)]
        roe = ni[-1] / f.total_equity if ni and f.total_equity and f.total_equity > 0 else math.nan
        risk = risk_stats(close, bench) if len(close) > 20 else {}
        bt = trend_backtest(close)
        comps = {
            "Buffett": float(o.fundamental_score or 0),
            "Qualité": q.score,
            "Technique": float(tech.score) if tech else 50.0,
            "Scénarios": scenario_score(scen["prob_gain"], scen["prob_dd20"]),
            "Actualités": 50.0,
        }
        pre.append([t, f, o, tech, q, scen, target, risk, bt, roe, comps])

    pre.sort(key=lambda x: -combine(x[-1]))
    deals: list[Deal] = []
    for i, (t, f, o, tech, q, scen, target, risk, bt, roe, comps) in enumerate(pre):
        news = NewsSummary()
        if i < top_news:
            progress(0.85 + 0.15 * i / max(len(pre), 1), f"Actualités : {f.name}")
            news = fetch_news_fn(f.name, t)
            comps["Actualités"] = news_score(news)
        reasons, risks = explain(o, tech, scen, risk, bt, news, analyze(f, dcf), q)
        deals.append(
            Deal(
                ticker=t,
                name=f.name,
                sector=f.sector,
                currency=f.currency,
                logo_url=logo_url(f.website),
                category=o.category.value,
                price=o.price,
                buy_price=o.buy_price,
                intrinsic_value=o.intrinsic_value,
                upside=o.upside,
                score=round(combine(comps), 1),
                components={k: round(v, 1) for k, v in comps.items()},
                signal=tech.signal if tech else "n/d",
                target_6m=target["6m"],
                target_1y=target["1y"],
                target_1y_low=target["low"],
                target_1y_high=target["high"],
                prob_gain_1y=scen["prob_gain"],
                prob_drawdown_20_1y=scen["prob_dd20"],
                volatility=risk.get("volatility", math.nan),
                max_drawdown=risk.get("max_drawdown", math.nan),
                beta=risk.get("beta", math.nan),
                sharpe_3y=risk.get("sharpe_3y", math.nan),
                fcf_yield=scen["fcf_yield"],
                roe=roe,
                rsi=tech.rsi if tech else math.nan,
                above_ma200=tech.above_ma200 if tech else None,
                backtest=bt,
                reasons=reasons,
                risks=risks,
                headlines=[asdict(h) for h in news.headlines[:5]],
                news_sentiment=news.sentiment,
                news_available=news.available,
                tests=[
                    {"name": x.name, "status": x.status.value, "detail": x.detail}
                    for x in analyze(f, dcf).tests
                ],
                piotroski=q.piotroski.score,
                piotroski_criteria=[asdict(c) for c in q.piotroski.criteria],
                altman_z=q.altman.z,
                altman_zone=q.altman.zone,
                altman_partial=q.altman.partial,
            )
        )
    deals.sort(key=lambda d: -d.score)
    now = datetime.now(PARIS)
    progress(1.0, "Terminé")
    return DealsResult(
        date=now.date().isoformat(),
        generated_at=now.isoformat(timespec="minutes"),
        universe_size=len(tickers),
        analysed=len(funds),
        category_counts=counts,
        deals=deals,
        errors=errors,
    )
