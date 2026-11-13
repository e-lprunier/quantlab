import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.buffett import Fundamentals, analyze
from quantlab.deals import WEIGHTS, DealsResult, build_deals
from quantlab.deals.engine import (
    BENCHMARK,
    combine,
    logo_url,
    risk_stats,
    scenario_score,
    trend_backtest,
)
from quantlab.deals.news import (
    Headline,
    NewsSummary,
    fetch_news,
    headline_tone,
    parse_rss,
    search_query,
)

PAGE = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "views" / "4_Bonnes_affaires.py"

RSS = """<?xml version="1.0"?><rss><channel>
<item><title>LVMH bondit après des ventes record - Les Echos</title><link>https://a</link>
<source url="https://lesechos.fr">Les Echos</source>
<pubDate>Fri, 13 Nov 2026 08:00:00 GMT</pubDate></item>
<item><title>LVMH : avertissement sur la Chine, le titre chute - BFM</title><link>https://b</link>
<source url="https://bfm.fr">BFM</source><pubDate>bad date</pubDate></item>
<item><title>LVMH nomme un nouveau directeur</title><link>https://c</link></item>
<item><title>LVMH Cours Action MC, Cotation Bourse Euronext Paris - Boursorama</title></item>
</channel></rss>"""


def company(ticker="A", price=25.0, **over) -> Fundamentals:
    base = dict(
        ticker=ticker,
        name=f"{ticker} SA",
        years=[2022, 2023, 2024, 2025],
        net_income=[5e9, 5.5e9, 6e9, 6.2e9],
        free_cash_flow=[4e9, 4.5e9, 5e9, 5.2e9],
        ebit=[8e9, 8.5e9, 9e9, 9.4e9],
        interest_expense=[0.5e9] * 4,
        total_equity=30e9,
        net_debt=5e9,
        market_cap=price * 1e9,
        shares=1e9,
        price=price,
        currency="EUR",
        sector="Industrials",
        website="https://www.example.com/fr",
    )
    base.update(over)
    return Fundamentals(**base)


IV = analyze(company()).intrinsic_value


def prices(n=1260, mu=0.0006, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(mu, 0.013, n))),
        index=pd.bdate_range("2021-11-01", periods=n),
    )
    return pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99, "Volume": 1e6})


def fake_prices(ts):
    return {t: prices(seed=i) for i, t in enumerate(ts)}


# ----------------------------------------------------------------------------- actualités


def test_headline_tone():
    assert headline_tone("LVMH bondit après des résultats record") == 1
    assert headline_tone("Stellantis chute après un avertissement") == -1
    assert headline_tone("Assemblée générale le 12 mai") == 0
    assert headline_tone("Le titre DÉGRINGOLE") == -1  # accents et majuscules


def test_search_query():
    assert search_query("Whatever", "MC.PA") == "LVMH"
    assert search_query("Schneider Electric S.E.") == "Schneider Electric"
    assert search_query("Compagnie de Saint-Gobain S.A.") == "Saint-Gobain"
    assert search_query("ASML Holding N.V.") == "ASML"


def test_parse_rss_strips_source_and_handles_bad_dates():
    heads = parse_rss(RSS)
    assert [h.title for h in heads] == [
        "LVMH bondit après des ventes record",
        "LVMH : avertissement sur la Chine, le titre chute",
        "LVMH nomme un nouveau directeur",
    ]
    assert heads[0].source == "Les Echos" and heads[0].published.startswith("2026-11-13")
    assert heads[1].published == "" and [h.tone for h in heads] == [1, -1, 0]


def test_fetch_news_uses_query_and_never_raises():
    seen = []
    n = fetch_news("LVMH SE", "MC.PA", get=lambda url: seen.append(url) or RSS)
    assert n.available and len(n.headlines) == 3 and n.sentiment == pytest.approx(0)
    assert "LVMH" in seen[0] and "when%3A7d" in seen[0] and "bourse" in seen[0]

    def boom(url):
        raise ConnectionError("offline")

    empty = fetch_news("X", get=boom)
    assert not empty.available and empty.headlines == []


# ----------------------------------------------------------------------------- briques


def test_logo_url():
    assert logo_url("https://www.lvmh.com/fr") == (
        "https://www.google.com/s2/favicons?domain=lvmh.com&sz=128"
    )
    assert logo_url("airliquide.com").endswith("domain=airliquide.com&sz=128")
    assert logo_url("") == ""


def test_weights_and_scores():
    assert sum(WEIGHTS.values()) == pytest.approx(1)
    assert combine({k: 100 for k in WEIGHTS}) == pytest.approx(100)
    assert scenario_score(0.8, 0.0) == pytest.approx(100)
    assert scenario_score(0.3, 1.0) == pytest.approx(0)
    assert scenario_score(math.nan, 0.5) == 50


def test_risk_stats_beta_of_benchmark_is_one():
    c = prices()["Close"]
    r = risk_stats(c, c)
    assert r["beta"] == pytest.approx(1.0)
    assert 0.1 < r["volatility"] < 0.4 and r["max_drawdown"] < 0


def test_trend_backtest_keys_and_short_history():
    bt = trend_backtest(prices()["Close"])
    assert set(bt) == {
        "years",
        "trend_return",
        "hold_return",
        "trend_max_drawdown",
        "hold_max_drawdown",
    }
    assert trend_backtest(prices(n=200)["Close"]) == {}


# ----------------------------------------------------------------------------- pipeline


def test_build_deals_keeps_only_buffett_candidates_sorted_and_serializable():
    spec = {"CHEAP": 0.5, "NEAR": 0.85, "DEAR": 2.0, "BAD": None, "BANK": "bank"}

    def fetch(t):
        s = spec[t]
        if s is None:
            return company(t, net_income=[1e9, 1e9, 1e9, -1e9])
        if s == "bank":
            return company(t, sector="Financial Services")
        return company(t, price=s * IV)

    calls = []

    def news(name, ticker):
        calls.append(ticker)
        return NewsSummary([Headline(f"{name} bondit", "https://x", "S", "", 1)], 1.0, True)

    res = build_deals(
        list(spec) + ["NOPE"],
        lambda t: fetch(t) if t in spec else 1 / 0,
        fake_prices,
        news,
        top_news=1,
        n_paths=300,
    )
    assert {d.ticker for d in res.deals} == {"CHEAP", "NEAR"}
    assert res.category_counts["TROP CHÈRE"] == 1 and res.category_counts["ÉCARTÉE"] == 1
    assert res.category_counts["NON APPLICABLE"] == 1
    assert "NOPE" in res.errors and res.analysed == 5 and res.universe_size == 6
    assert [d.score for d in res.deals] == sorted((d.score for d in res.deals), reverse=True)
    assert len(calls) == 1  # actualités seulement pour les meilleures candidates
    top = res.deals[0]
    assert top.reasons and top.reasons[0].startswith("Passe les 3 tests")
    assert top.target_1y_low <= top.target_1y <= top.target_1y_high
    assert top.logo_url.endswith("domain=example.com&sz=128")
    assert set(top.components) == set(WEIGHTS)
    back = DealsResult.from_json(res.to_json())
    assert back.deals[0].ticker == top.ticker and back.deals[0].components == top.components


def test_build_deals_survives_price_and_news_failures():
    def no_prices(ts):
        raise ConnectionError("offline")

    res = build_deals(
        ["A"],
        lambda t: company(t, price=0.5 * IV),
        no_prices,
        lambda n, t: NewsSummary(),
        n_paths=100,
    )
    assert len(res.deals) == 1 and "cours" in res.errors
    d = res.deals[0]
    assert math.isnan(d.target_1y) and d.components["Technique"] == 50
    assert BENCHMARK not in res.errors


def test_page_smoke_offline(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import quantlab.deals as deals_pkg

    real = deals_pkg.build_deals

    def fake_build(tickers, on_progress=None, **kw):
        return real(
            ["A", "B"],
            lambda t: company(t, price=(0.5 if t == "A" else 0.85) * IV),
            fake_prices,
            lambda n, t: NewsSummary([Headline("A bondit", "https://x", "S", "", 1)], 1.0, True),
            n_paths=200,
            on_progress=on_progress,
        )

    monkeypatch.setattr(deals_pkg, "build_deals", fake_build)
    at = AppTest.from_file(str(PAGE), default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    assert "💎 Bonnes affaires (score ≥ seuil)" in labels
    assert any("Pourquoi maintenant" in m.value for m in at.markdown)
