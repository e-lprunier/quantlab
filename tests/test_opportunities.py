import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.buffett import Fundamentals, analyze
from quantlab.indicators import technical_report
from quantlab.opportunities import (
    UNIVERSES,
    Category,
    buy_price,
    classify,
    fetch_all,
    global_score,
    screen,
)

PAGE = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "views" / "3_Opportunites.py"
M = 1e6


def company(ticker="SAINE", price=25.0, **over) -> Fundamentals:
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
    )
    base.update(over)
    return Fundamentals(**base)


def value_of(f: Fundamentals) -> float:
    return analyze(f).intrinsic_value


def test_universes_have_no_duplicates_within_lists():
    for name, tickers in UNIVERSES.items():
        assert len(tickers) == len(set(tickers)), name
        assert all(t == t.strip().upper() for t in tickers)


def test_buy_price():
    assert buy_price(100.0, 0.3) == pytest.approx(70.0)
    assert math.isnan(buy_price(-5.0, 0.3)) and math.isnan(buy_price(math.nan, 0.3))


def test_categories_follow_price_vs_value():
    iv = value_of(company())
    assert iv > 0
    cheap = classify(analyze(company(price=0.5 * iv)), margin=0.3)
    near = classify(analyze(company(price=0.9 * iv)), margin=0.3)
    dear = classify(analyze(company(price=1.5 * iv)), margin=0.3)
    assert cheap.category == Category.OPPORTUNITY and cheap.buy_price == pytest.approx(0.7 * iv)
    assert near.category == Category.WATCH
    assert dear.category == Category.EXPENSIVE
    assert cheap.upside > near.upside > 0 > dear.upside


def test_failed_test_is_rejected_even_if_cheap():
    o = classify(analyze(company(price=1.0, free_cash_flow=[4e9, 4e9, 5e9, -1e9])))
    assert o.category == Category.REJECTED and "Cash" in o.reason


def test_banks_are_not_applicable():
    o = classify(analyze(company(sector="Financial Services")))
    assert o.category == Category.NOT_APPLICABLE


def test_margin_changes_the_verdict():
    iv = value_of(company())
    f = company(price=0.8 * iv)
    assert classify(analyze(f), margin=0.3).category == Category.WATCH
    assert classify(analyze(f), margin=0.1).category == Category.OPPORTUNITY


def uptrend_ohlcv(n=300, down=False) -> pd.DataFrame:
    c = pd.Series(np.linspace(100, 50, n) if down else np.linspace(50, 100, n))
    return pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99, "Volume": 1e6})


def test_global_score_weights_and_fallbacks():
    assert global_score(80, 40, 0.6) == pytest.approx(64)
    assert global_score(None, 40, 0.6) == 40 and global_score(80, None, 0.6) == 80
    assert math.isnan(global_score(None, None, 0.6))


def test_downtrend_is_flagged_on_opportunities():
    iv = value_of(company())
    tech = technical_report(uptrend_ohlcv(down=True)["Close"])
    o = classify(analyze(company(price=0.5 * iv)), tech=tech)
    assert o.category == Category.OPPORTUNITY and "baissière" in o.reason
    assert o.global_score < o.fundamental_score  # la technique tire le score vers le bas


def test_banks_get_a_technical_score_only():
    tech = technical_report(uptrend_ohlcv()["Close"])
    o = classify(analyze(company(sector="Financial Services")), tech=tech)
    assert o.category == Category.NOT_APPLICABLE and o.fundamental_score is None
    assert o.global_score == tech.score


def test_fetch_all_survives_errors_and_reports_progress():
    calls = []

    def fetch(t):
        if t == "BAD":
            raise ValueError("ticker invalide")
        return company(t)

    ok, errors = fetch_all(["A", "BAD", "B"], fetch, on_progress=lambda i, n: calls.append((i, n)))
    assert set(ok) == {"A", "B"} and errors == {"BAD": "ticker invalide"}
    assert calls[-1] == (3, 3)


def test_screen_sorts_by_category_then_global_score():
    iv = value_of(company())
    funds = {
        "DEAR": company("DEAR", price=2 * iv),
        "OK_DOWN": company("OK_DOWN", price=0.4 * iv),
        "OK_UP": company("OK_UP", price=0.6 * iv),
        "BAD": company("BAD", net_income=[1e9, 1e9, 1e9, -1e9]),
    }
    ohlcv = {t: uptrend_ohlcv(down=(t == "OK_DOWN")) for t in funds}
    res = screen(funds, ohlcv, margin=0.3)
    assert [o.ticker for o in res] == ["OK_UP", "OK_DOWN", "DEAR", "BAD"]
    assert all(o.tech is not None for o in res)


def test_page_smoke_offline(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import quantlab.buffett.provider as prov
    import quantlab.opportunities as opp

    iv = value_of(company())
    prices = {"CHEAP": 0.5 * iv, "DEAR": 2 * iv}

    def fake_fetch(t):
        if t not in prices:
            raise ValueError("introuvable")
        return company(t, price=prices[t])

    monkeypatch.setattr(prov, "fetch_fundamentals", fake_fetch)
    monkeypatch.setattr(opp, "fetch_ohlcv", lambda ts: {t: uptrend_ohlcv() for t in ts})
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.info) >= 1  # invite à lancer le scan, pas de requête automatique
    at.text_area[0].set_value("CHEAP, DEAR, NOPE")
    at.run()
    next(b for b in at.button if b.label.startswith("🔍 Scanner")).click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["🟢 Opportunités"] == "1" and metrics["🔵 Trop chères"] == "1"
    assert metrics["⏱️ Bon moment technique"] == "1"
    assert len(at.selectbox) >= 2  # sélecteur du détail technique
