import math

import pandas as pd
import pytest

from quantlab.buffett import Fundamentals, analyze
from quantlab.buffett.provider import fetch_fundamentals
from quantlab.opportunities import Category, classify
from quantlab.quality import altman, piotroski, quality_report


def company(improving: bool = True, **over) -> Fundamentals:
    """Entreprise sur 2 ans : tout s'améliore (improving) ou tout se dégrade."""
    if improving:
        series = dict(
            net_income=[4e9, 6e9],
            operating_cash_flow=[7e9, 8e9],
            total_assets=[60e9, 62e9],
            long_term_debt=[12e9, 10e9],
            current_assets=[20e9, 24e9],
            current_liabilities=[15e9, 15e9],
            shares_issued=[1.00e9, 0.98e9],
            revenue=[40e9, 45e9],
            gross_profit=[16e9, 19e9],
            ebit=[7e9, 9e9],
        )
    else:
        series = dict(
            net_income=[3e9, -1e9],
            operating_cash_flow=[2e9, -1.5e9],
            total_assets=[60e9, 64e9],
            long_term_debt=[10e9, 20e9],
            current_assets=[20e9, 14e9],
            current_liabilities=[15e9, 18e9],
            shares_issued=[1.0e9, 1.2e9],
            revenue=[45e9, 38e9],
            gross_profit=[18e9, 13e9],
            ebit=[5e9, -0.5e9],
        )
    base = dict(
        ticker="X",
        name="X SA",
        years=[2024, 2025],
        free_cash_flow=[3e9, 3e9],
        interest_expense=[0.5e9, 0.5e9],
        total_equity=25e9,
        net_debt=5e9,
        market_cap=50e9,
        shares=1e9,
        price=50.0,
        currency="EUR",
        sector="Industrials",
        retained_earnings=15e9,
        total_liabilities=37e9,
        **series,
    )
    base.update(over)
    return Fundamentals(**base)


def test_piotroski_perfect_and_terrible():
    good, bad = piotroski(company(True)), piotroski(company(False))
    assert good.available == 9 and good.points == 9 and good.score == 9
    assert good.label == "Excellente"
    assert bad.available == 9 and bad.score == 0 and bad.label == "Faible"
    assert all(c.passed for c in good.criteria) and not any(c.passed for c in bad.criteria)


def test_piotroski_ignores_missing_criteria_and_rescales():
    f = company(True, gross_profit=[], shares_issued=[math.nan, math.nan])
    p = piotroski(f)
    assert p.available == 7 and p.points == 7 and p.score == 9
    assert [c.passed for c in p.criteria].count(None) == 2
    few = piotroski(company(True, total_assets=[], long_term_debt=[], current_assets=[]))
    assert few.available < 6 and few.score is None and few.label == "Données insuffisantes"


def test_altman_formula_and_zones():
    f = company(True)
    z = altman(f)
    expected = (
        1.2 * (24e9 - 15e9) / 62e9
        + 1.4 * 15e9 / 62e9
        + 3.3 * 9e9 / 62e9
        + 0.6 * 50e9 / 37e9
        + 1.0 * 45e9 / 62e9
    )
    assert z.z == pytest.approx(expected) and not z.partial
    assert z.zone == ("Sûre" if expected > 2.99 else "Grise")
    distressed = altman(company(False, market_cap=5e9, retained_earnings=-10e9))
    assert distressed.zone == "Détresse"


def test_altman_partial_and_missing():
    z = altman(company(True, retained_earnings=math.nan))
    assert z.partial and z.components["Bénéfices accumulés / actif"] == 0
    assert altman(company(True, total_assets=[])).zone == "n/d"
    # dettes totales déduites de actif - capitaux propres si absentes
    z2 = altman(company(True, total_liabilities=math.nan))
    assert z2.components["Capitalisation / dettes"] == pytest.approx(50e9 / (62e9 - 25e9))


def test_quality_score():
    assert quality_report(company(True)).score >= 85
    assert quality_report(company(False, market_cap=5e9)).score <= 5
    empty = quality_report(company(True, total_assets=[], revenue=[], gross_profit=[]))
    assert empty.score == pytest.approx(50)


def buffett_ok(**over) -> Fundamentals:
    """Passe les tests Buffett (4 ans) mais avec la qualité choisie."""
    f = company(**over)
    f.years = [2022, 2023, 2024, 2025]
    f.net_income = [5e9, 5.5e9, 6e9, 6.2e9]
    f.free_cash_flow = [4e9, 4.5e9, 5e9, 5.2e9]
    f.ebit = [8e9, 8.5e9, 9e9, 9.4e9]
    f.interest_expense = [0.5e9] * 4
    f.price = 1.0
    return f


def test_classify_rejects_very_weak_piotroski_including_zero():
    f = buffett_ok(improving=False)
    q = quality_report(f)
    f2 = Fundamentals(**{**f.__dict__, "net_income": [5e9, 5.5e9, 6e9, 6.2e9]})
    o = classify(analyze(f2), quality=q)
    assert q.piotroski.score <= 2
    assert o.category == Category.REJECTED and "Piotroski" in o.reason
    assert classify(analyze(f2)).category != Category.REJECTED  # sans score qualité


def test_quality_raises_global_score():
    f = buffett_ok(improving=True)
    good = classify(analyze(f), quality=quality_report(f))
    bad_q = quality_report(company(False, market_cap=5e9))
    bad_q.piotroski.points = 4  # moyen, pas écarté
    weak = classify(analyze(f), quality=bad_q)
    assert good.category == weak.category == Category.OPPORTUNITY
    assert good.global_score > weak.global_score


def test_provider_maps_extra_statement_rows():
    d = pd.to_datetime(["2024-12-31", "2025-12-31"])

    class T:
        def __init__(self, symbol):
            self.income_stmt = pd.DataFrame(
                {
                    "Net Income": [4e9, 6e9],
                    "EBIT": [7e9, 9e9],
                    "Interest Expense": [5e8, 5e8],
                    "Total Revenue": [40e9, 45e9],
                    "Gross Profit": [16e9, 19e9],
                },
                index=d,
            ).T
            self.cashflow = pd.DataFrame(
                {"Free Cash Flow": [3e9, 3e9], "Operating Cash Flow": [7e9, 8e9]}, index=d
            ).T
            self.balance_sheet = pd.DataFrame(
                {
                    "Stockholders Equity": [24e9, 25e9],
                    "Total Debt": [12e9, 10e9],
                    "Total Assets": [60e9, 62e9],
                    "Current Assets": [20e9, 24e9],
                    "Current Liabilities": [15e9, 15e9],
                    "Long Term Debt": [12e9, 10e9],
                    "Ordinary Shares Number": [1e9, 0.98e9],
                    "Retained Earnings": [14e9, 15e9],
                    "Total Liabilities Net Minority Interest": [36e9, 37e9],
                },
                index=d,
            ).T
            self.info = {
                "longName": "X",
                "currentPrice": 50.0,
                "marketCap": 50e9,
                "sharesOutstanding": 1e9,
                "currency": "EUR",
                "financialCurrency": "EUR",
            }

    f = fetch_fundamentals("X", ticker_factory=T)
    assert f.total_assets == [60e9, 62e9] and f.gross_profit == [16e9, 19e9]
    assert f.retained_earnings == 15e9 and f.total_liabilities == 37e9
    assert piotroski(f).available == 9


def test_altman_alert_only_when_piotroski_is_weak():
    weak = quality_report(company(False, market_cap=5e9, retained_earnings=-10e9))
    assert weak.altman.zone == "Détresse" and weak.piotroski.score <= 4 and weak.altman_alert
    healthy_but_low_z = quality_report(
        company(True, market_cap=1e9, retained_earnings=-20e9, current_assets=[10e9, 10e9])
    )
    assert healthy_but_low_z.altman.zone == "Détresse"
    assert healthy_but_low_z.piotroski.score >= 7 and not healthy_but_low_z.altman_alert
    assert healthy_but_low_z.score == pytest.approx(healthy_but_low_z.piotroski.score / 9 * 100)
