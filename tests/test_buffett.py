import math
from pathlib import Path

import pandas as pd
import pytest

from quantlab.buffett import DCFParams, Fundamentals, Status, analyze, intrinsic_value_per_share
from quantlab.buffett.analysis import check_cash, check_debt, check_earnings
from quantlab.buffett.provider import DataUnavailable, fetch_fundamentals, search_companies

PAGE = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "pages" / "1_Methode_Buffett.py"
M = 1e6


def stellantis() -> Fundamentals:
    """Chiffres approximatifs de la vidéo : le cas d'école du piège."""
    return Fundamentals(
        ticker="STLAP.PA",
        name="Stellantis",
        years=[2022, 2023, 2024, 2025],
        net_income=[16800 * M, 18600 * M, 5500 * M, -22000 * M],
        free_cash_flow=[10000 * M, 12300 * M, -6700 * M, -13000 * M],
        ebit=[24000 * M, 22000 * M, 3000 * M, -20000 * M],
        interest_expense=[1000 * M, 1100 * M, 1200 * M, 1175 * M],
        total_equity=61.7e9,
        net_debt=-6e9,
        market_cap=11e9,
        shares=2.9e9,
        price=3.78,
        currency="EUR",
        sector="Consumer Cyclical",
    )


def healthy(price: float = 40.0, **over) -> Fundamentals:
    base = dict(
        ticker="SAINE",
        name="Saine SA",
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


def test_stellantis_is_a_trap():
    r = analyze(stellantis())
    assert [t.status for t in r.tests] == [Status.FAIL] * 3
    assert r.decision == "ÉVITER" and "Piège" in r.verdict
    assert r.intrinsic_value < 0 and r.valuation_points == 0
    assert r.score == 0


def test_cheap_healthy_company_is_a_buy():
    r = analyze(healthy(price=25.0))
    assert r.decision == "ACHETER" and r.score == 100
    assert r.margin_of_safety > 0.3


def test_expensive_healthy_company_is_not_a_buy():
    r = analyze(healthy(price=80.0))
    assert r.decision == "ÉVITER" or r.decision == "SURVEILLER"
    assert r.decision != "ACHETER"
    assert r.margin_of_safety < 0


def test_one_failed_test_forces_avoid_even_if_cheap():
    r = analyze(healthy(price=1.0, net_income=[5e9, 5.5e9, 6e9, -1e9]))
    assert r.decision == "ÉVITER"


def test_debt_thresholds():
    assert check_debt(healthy(ebit=[0, 0, 0, 0.4e9])).status == Status.FAIL
    assert check_debt(healthy(ebit=[0, 0, 0, 1.0e9])).status == Status.WARN
    assert check_debt(healthy()).status == Status.PASS
    assert check_debt(healthy(interest_expense=[0.0] * 4)).status == Status.PASS


def test_missing_data_is_not_a_pass():
    nan = math.nan
    f = healthy(
        net_income=[nan, nan, 5e9, 6e9],
        free_cash_flow=[nan] * 4,
        ebit=[nan] * 4,
        interest_expense=[nan] * 4,
    )
    assert check_earnings(f).status == Status.NA
    assert check_cash(f).status == Status.NA
    assert check_debt(f).status == Status.NA


def test_nan_year_is_ignored_not_counted_as_pass_or_fail():
    f = healthy(net_income=[5e9, math.nan, 6e9, 6.2e9])
    assert check_earnings(f).status == Status.PASS


def test_banks_are_not_applicable():
    r = analyze(healthy(sector="Financial Services"))
    assert r.decision == "NON APPLICABLE" and r.tests == []


def test_dcf_responds_to_parameters():
    f = healthy()
    low = intrinsic_value_per_share(f, DCFParams(discount=0.12))
    high = intrinsic_value_per_share(f, DCFParams(discount=0.08))
    assert high > low
    assert intrinsic_value_per_share(f, DCFParams(growth=0.03)) > intrinsic_value_per_share(f)


# ------------------------------------------------------------------ provider ----


class FakeTicker:
    def __init__(self, symbol, info=None):
        self.symbol = symbol
        d = pd.to_datetime(["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"])
        self.income_stmt = pd.DataFrame(
            {
                "Net Income": [5e9, 5.5e9, 6e9, 6.2e9],
                "EBIT": [8e9, 8.5e9, 9e9, 9.4e9],
                "Interest Expense": [5e8, 5e8, 5e8, 5e8],
            },
            index=d,
        ).T
        self.cashflow = pd.DataFrame({"Free Cash Flow": [4e9, 4.5e9, 5e9, 5.2e9]}, index=d).T
        self.balance_sheet = pd.DataFrame(
            {
                "Stockholders Equity": [20e9, 25e9, 28e9, 30e9],
                "Total Debt": [10e9] * 4,
                "Cash Cash Equivalents And Short Term Investments": [3e9, 4e9, 4.5e9, 5e9],
            },
            index=d,
        ).T
        self.info = info or {
            "longName": "Saine SA",
            "currentPrice": 40.0,
            "marketCap": 40e9,
            "sharesOutstanding": 1e9,
            "currency": "EUR",
            "financialCurrency": "EUR",
            "sector": "Industrials",
        }


def test_fetch_fundamentals_maps_yahoo_frames():
    f = fetch_fundamentals("SAINE", ticker_factory=FakeTicker)
    assert f.years == [2022, 2023, 2024, 2025]
    assert f.net_income[-1] == 6.2e9 and f.net_debt == 5e9 and f.total_equity == 30e9
    assert analyze(f).decision in {"ACHETER", "SURVEILLER"}


def test_fetch_converts_price_currency():
    class UsdQuoted(FakeTicker):
        def __init__(self, symbol):
            super().__init__(
                symbol,
                {
                    "longName": "X",
                    "currentPrice": 44.0,
                    "marketCap": 44e9,
                    "sharesOutstanding": 1e9,
                    "currency": "USD",
                    "financialCurrency": "EUR",
                },
            )

        def history(self, period):
            return pd.DataFrame({"Close": [0.9, 0.5]})

    f = fetch_fundamentals("X", ticker_factory=UsdQuoted)
    assert f.price == pytest.approx(22.0) and f.currency == "EUR" and "converti" in f.fx_note


def test_fetch_raises_when_no_data():
    class Empty:
        def __init__(self, symbol):
            self.info, self.income_stmt = {}, pd.DataFrame()
            self.cashflow = self.balance_sheet = pd.DataFrame()

    with pytest.raises(DataUnavailable):
        fetch_fundamentals("NOPE", ticker_factory=Empty)


def test_search_filters_equities():
    class S:
        def __init__(self, q, max_results):
            self.quotes = [
                {
                    "symbol": "STLAP.PA",
                    "longname": "Stellantis N.V.",
                    "exchDisp": "Paris",
                    "quoteType": "EQUITY",
                },
                {"symbol": "STLA", "shortname": "ETF", "quoteType": "ETF"},
            ]

    out = search_companies("stellantis", search_factory=S)
    assert [o["symbol"] for o in out] == ["STLAP.PA"]
    assert search_companies("  ", search_factory=S) == []


def test_page_smoke_end_to_end(monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    import quantlab.buffett.provider as prov

    monkeypatch.setattr(
        prov,
        "search_companies",
        lambda q, limit=8: [{"symbol": "SAINE", "name": "Saine SA", "exchange": "Paris"}],
    )
    monkeypatch.setattr(prov, "fetch_fundamentals", lambda t: healthy(price=25.0))

    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception and len(at.info) == 1  # état initial : invite à chercher
    at.text_input[0].set_value("saine")
    next(b for b in at.button if b.label == "Rechercher").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("ACHETER" in m.value for m in at.markdown)
