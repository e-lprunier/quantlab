import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.valuation import (
    CompanyFinancials,
    DCFAssumptions,
    LBOAssumptions,
    Peer,
    WACCInputs,
    central_value,
    default_assumptions,
    default_wacc,
    equity_bridge,
    fetch_peer,
    fetch_peers,
    football_field,
    from_table,
    from_yahoo,
    implied_ranges,
    max_entry_ev,
    median_beta,
    peer_multiples,
    read_table_file,
    run_dcf,
    run_lbo,
    sensitivity,
    size_premium_for,
    template_frame,
    transaction_multiples,
)

PAGE = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "views" / "6_MA.py"


def pme(**kw) -> CompanyFinancials:
    return from_table(template_frame(), "PME", total_debt=12, cash=4, **kw)


# ----------------------------------------------------------------------------- données


def test_from_table_scales_sorts_and_derives_ebit():
    t = template_frame()[["2025", "2023", "2024", "2022"]]  # colonnes dans le désordre
    f = from_table(t, "X", total_debt=10, cash=3, minorities=1, shares=2e6)
    assert f.years == [2022, 2023, 2024, 2025]
    assert f.revenue[-1] == pytest.approx(54.2e6) and f.ebit[-1] == pytest.approx((8.4 - 2.1) * 1e6)
    assert f.net_debt == pytest.approx(7e6) and f.minorities == 1e6 and not f.listed
    assert f.history_frame().loc["Marge d'EBITDA", 2025] == pytest.approx(8.4 / 54.2)


def test_from_table_validation():
    with pytest.raises(ValueError, match="Lignes manquantes"):
        from_table(template_frame().drop("EBITDA"), "X")
    bad = template_frame()
    bad.columns = ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="années"):
        from_table(bad, "X")
    neg = template_frame()
    neg.loc["Chiffre d'affaires", "2025"] = -1
    with pytest.raises(ValueError, match="chiffre d'affaires"):
        from_table(neg, "X")


def test_read_excel_and_csv_roundtrip():
    buf = io.BytesIO()
    template_frame().to_excel(buf)
    xl = read_table_file(buf.getvalue(), "comptes.xlsx")
    assert list(xl.columns) == ["2022", "2023", "2024", "2025"]
    assert from_table(xl, "X").last("ebitda") == pytest.approx(8.4e6)
    csv_fr = template_frame().to_csv(sep=";", decimal=",").encode("utf-8-sig")
    assert from_table(read_table_file(csv_fr, "c.csv"), "X").last("revenue") == pytest.approx(
        54.2e6
    )
    with pytest.raises(ValueError, match="Format"):
        read_table_file(b"x", "c.pdf")


def test_from_yahoo_maps_statements():
    d = pd.to_datetime(["2023-12-31", "2024-12-31", "2025-12-31"])

    class T:
        def __init__(self, s):
            self.income_stmt = pd.DataFrame(
                {
                    "Total Revenue": [900e6, 1000e6, 1100e6],
                    "EBIT": [90e6, 110e6, 130e6],
                    "EBITDA": [140e6, 165e6, 190e6],
                    "Net Income": [60e6, 70e6, 85e6],
                    "Tax Rate For Calcs": [0.26, 0.25, 0.25],
                    "Interest Expense": [8e6, 9e6, 10e6],
                },
                index=d,
            ).T
            self.cashflow = pd.DataFrame(
                {
                    "Depreciation And Amortization": [50e6, 55e6, 60e6],
                    "Capital Expenditure": [-45e6, -50e6, -55e6],
                    "Change In Working Capital": [-5e6, -6e6, -7e6],
                },
                index=d,
            ).T
            self.balance_sheet = pd.DataFrame(
                {
                    "Total Debt": [200e6, 210e6, 220e6],
                    "Minority Interest": [5e6, 5e6, 6e6],
                    "Cash Cash Equivalents And Short Term Investments": [80e6, 90e6, 100e6],
                },
                index=d,
            ).T
            self.info = {
                "longName": "Démo SA",
                "currentPrice": 40.0,
                "marketCap": 1.6e9,
                "sharesOutstanding": 40e6,
                "currency": "EUR",
                "financialCurrency": "EUR",
                "beta": 1.1,
                "sector": "Industrials",
                "industryKey": "machinery",
                "fiftyTwoWeekHigh": 45.0,
                "fiftyTwoWeekLow": 30.0,
            }

    f = from_yahoo("demo.pa", ticker_factory=T)
    assert f.listed and f.ticker == "DEMO.PA" and f.years == [2023, 2024, 2025]
    assert f.capex[-1] == 55e6 and f.delta_nwc[-1] == 7e6 and f.da[-1] == 60e6
    assert f.net_debt == 120e6 and f.minorities == 6e6 and f.tax_rate == 0.25
    assert f.enterprise_value == pytest.approx(1.6e9 + 120e6 + 6e6)
    assert f.interest_expense == 10e6 and f.industry_key == "machinery"


# ----------------------------------------------------------------------------- WACC et DCF


def test_wacc_formula_and_size_premium():
    w = WACCInputs(0.03, 0.06, 1.2, 0.01, 0.05, 0.3, 0.25)
    assert w.cost_of_equity == pytest.approx(0.03 + 1.2 * 0.06 + 0.01)
    assert w.wacc == pytest.approx(0.7 * 0.112 + 0.3 * 0.05 * 0.75)
    assert size_premium_for(20e6) > size_premium_for(500e6) > size_premium_for(10e9) == 0


def test_default_wacc_fallbacks():
    f = pme()
    w = default_wacc(f)
    assert w.beta == 1.0 and w.size_premium == 0.03 and w.debt_weight == 0.25  # PME ~59 M
    assert default_wacc(f, peer_beta=1.3).beta == 1.3


def test_dcf_matches_gordon_closed_form_for_constant_growth():
    f = pme()
    g, wacc = 0.03, 0.09
    a = DCFAssumptions(
        years=5,
        growth_start=g,
        terminal_growth=g,
        ebitda_margin=0.15,
        da_pct=0.04,
        capex_pct=0.05,
        nwc_pct_of_growth=0.1,
        mid_year=False,
    )
    r = run_dcf(f, a, wacc)
    fcff1 = r.projection.loc["Flux disponible (FCFF)"].iloc[0]
    assert r.enterprise_value == pytest.approx(fcff1 / (wacc - g), rel=1e-10)
    assert r.implied_perpetual_growth == pytest.approx(g, abs=1e-9)


def test_dcf_options_and_guards():
    f = pme()
    a = default_assumptions(f)
    base = run_dcf(f, a, 0.09)
    mid = run_dcf(f, a.with_(mid_year=False), 0.09)
    assert base.pv_flows == pytest.approx(mid.pv_flows * 1.09**0.5, rel=1e-9)
    ex = run_dcf(f, a.with_(terminal_method="exit_multiple", exit_multiple=8), 0.09)
    assert ex.terminal_value == pytest.approx(8 * ex.projection.loc["EBITDA"].iloc[-1])
    with pytest.raises(ValueError, match="WACC"):
        run_dcf(f, a.with_(terminal_growth=0.088), 0.09)
    with pytest.raises(ValueError, match="horizon"):
        run_dcf(f, a.with_(years=0), 0.09)


def test_sensitivity_decreases_with_wacc():
    f = pme()
    s = sensitivity(f, default_assumptions(f), 0.09)
    assert s.shape == (5, 5)
    col = s.iloc[:, 2].to_numpy()
    assert np.all(np.diff(col) < 0)
    row = s.iloc[0].to_numpy()
    assert np.all(np.diff(row) > 0)


def test_default_assumptions_from_history():
    a = default_assumptions(pme())
    assert a.growth_start == pytest.approx((54.2 / 42.0) ** (1 / 3) - 1, abs=1e-4)
    assert 0.14 < a.ebitda_margin < 0.16 and 0 < a.nwc_pct_of_growth < 0.3


def test_equity_bridge():
    f = pme(shares=1e6)
    b = equity_bridge(100e6, f, illiquidity=0.2)
    assert b.equity_value == pytest.approx(92e6) and b.equity_after_discount == pytest.approx(
        73.6e6
    )
    assert b.per_share == pytest.approx(73.6)


# ----------------------------------------------------------------------------- multiples


def test_implied_ranges_and_outliers():
    f = pme()
    r = {
        x.metric: x
        for x in implied_ranges(
            f,
            {"VE/EBITDA": [6, 7, 8, 9, 10, 250, -3, math.nan], "PER": [10, 12, 14], "VE/CA": [1.0]},
        )
    }
    assert r["VE/EBITDA"].n == 5 and r["VE/EBITDA"].median == 8
    assert r["VE/EBITDA"].ev_mid == pytest.approx(8 * 8.4e6)
    assert r["PER"].ev_mid == pytest.approx(12 * 4.1e6 + 8e6)  # + dette nette
    assert "VE/CA" not in r  # un seul comparable < minimum de 2


def test_fetch_peer_and_peers():
    class T:
        def __init__(self, s):
            self.s = s

        @property
        def info(self):
            if self.s == "BAD":
                return {}
            return {
                "shortName": self.s,
                "marketCap": 1e9,
                "enterpriseValue": 1.2e9,
                "ebitda": 150e6,
                "totalRevenue": 1e9,
                "trailingPE": 15,
                "beta": 0.9,
            }

    p = fetch_peer("aaa", ticker_factory=T)
    assert p.ev_ebitda == pytest.approx(8.0) and p.ev_sales == pytest.approx(1.2)
    ok, err = fetch_peers(["A", "BAD"], fetch=lambda t: fetch_peer(t, ticker_factory=T))
    assert len(ok) == 1 and "BAD" in err
    assert median_beta(ok) == 0.9 and peer_multiples(ok)["PER"] == [15]


def test_transaction_multiples_parse_editor_table():
    t = pd.DataFrame(
        {"Cible": ["A", "B", ""], "VE/EBITDA": [9.5, "10,0", None], "VE/CA": [1.2, None, None]}
    )
    out = transaction_multiples(t)
    assert out["VE/EBITDA"] == [9.5] and out["VE/CA"] == [1.2]


# ----------------------------------------------------------------------------- LBO et synthèse


def test_lbo_irr_and_max_price():
    f = pme()
    dcf = run_dcf(f, default_assumptions(f), 0.09)
    e = f.last("ebitda")
    a = LBOAssumptions(leverage=4, interest_rate=0.07, years=5, exit_multiple=8)
    cheap, dear = run_lbo(6 * e, dcf, e, a), run_lbo(9 * e, dcf, e, a)
    assert cheap.irr > dear.irr and cheap.exit_debt < cheap.debt
    p20 = max_entry_ev(0.20, dcf, e, a)
    assert run_lbo(p20, dcf, e, a).irr == pytest.approx(0.20, abs=1e-4)
    assert max_entry_ev(0.25, dcf, e, a) < p20
    with pytest.raises(ValueError, match="trop bas"):
        run_lbo(3 * e, dcf, e, a)


def test_football_field_and_central_value():
    f = pme()
    a = default_assumptions(f)
    dcf = run_dcf(f, a, 0.09)
    s = sensitivity(f, a, 0.09)
    comps = implied_ranges(f, {"VE/EBITDA": [7, 8, 9]})
    ff = football_field(f, dcf.enterprise_value, s, comps, [], (50e6, 60e6), illiquidity=0.2)
    assert [r.method for r in ff] == [
        "DCF",
        "Comparables VE/EBITDA",
        "LBO (prix payable par un fonds)",
    ]
    assert all(r.low <= r.mid <= r.high for r in ff)
    lo, hi = central_value(ff)
    assert lo < hi
    listed = CompanyFinancials(
        **{
            **f.__dict__,
            "listed": True,
            "shares": 1e6,
            "price": 50.0,
            "low_52w": 40.0,
            "high_52w": 60.0,
            "market_cap": 50e6,
        }
    )
    ff2 = football_field(listed, dcf.enterprise_value, s, [], [], None)
    assert ff2[-1].method.startswith("Cours") and ff2[-1].low == 40e6
    assert central_value(ff2) == central_value(ff2[:-1])


# ----------------------------------------------------------------------------- page


def test_page_manual_entry_runs_offline():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    next(r for r in at.radio if r.label == "Source des comptes").set_value("Saisie ou import Excel")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [mt.label for mt in at.metric]
    assert "Valeur des fonds propres (fourchette centrale)" in labels and "WACC" in labels
    assert any("Prix max pour un TRI de 20 %" == lbl for lbl in labels)


def test_page_listed_company_with_peers(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import quantlab.buffett.provider as prov
    import quantlab.valuation as val

    f = pme(shares=1e6)
    listed = CompanyFinancials(
        **{
            **f.__dict__,
            "listed": True,
            "ticker": "DEMO.PA",
            "price": 60.0,
            "market_cap": 60e6,
            "low_52w": 45.0,
            "high_52w": 70.0,
            "industry_key": "x",
            "beta": 1.1,
        }
    )
    peers = [
        Peer(f"P{i}", f"Pair {i}", "France", "EUR", 1e9, 1.1e9, 7 + i, 1.0 + i / 10, 14 + i, 1.0)
        for i in range(4)
    ]
    monkeypatch.setattr(
        prov,
        "search_companies",
        lambda q, limit=8: [{"symbol": "DEMO.PA", "name": "Démo", "exchange": "Paris"}],
    )
    monkeypatch.setattr(val, "from_yahoo", lambda t: listed)
    monkeypatch.setattr(val, "suggest_peers", lambda k, ex: ["P0", "P1", "P2", "P3"])
    monkeypatch.setattr(val, "fetch_peers", lambda ts: (peers, {}))

    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    at.text_input[0].set_value("demo")
    next(b for b in at.button if b.label == "Rechercher").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    next(b for b in at.button if b.label == "Charger les comparables").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [mt.label for mt in at.metric]
    assert "Capitalisation actuelle" in labels
    assert any("Comparables VE/EBITDA" in str(df.value.index.tolist()) for df in at.dataframe)


def test_pages_render_without_matplotlib(monkeypatch):
    """Streamlit Cloud n'installe pas matplotlib : aucun onglet ne doit en dépendre."""
    pytest.importorskip("streamlit")
    import sys

    from streamlit.testing.v1 import AppTest

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    next(r for r in at.radio if r.label == "Source des comptes").set_value("Saisie ou import Excel")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    pricer = PAGE.parent / "5_Pricer.py"
    at2 = AppTest.from_file(str(pricer), default_timeout=120).run()
    assert not at2.exception, [e.value for e in at2.exception]


def test_pages_survive_without_openpyxl(monkeypatch):
    """Si openpyxl manque, le modèle passe en CSV et l'import Excel renvoie un message clair."""
    pytest.importorskip("streamlit")
    import sys

    from streamlit.testing.v1 import AppTest

    buf = io.BytesIO()
    template_frame().to_excel(buf)  # vrai fichier Excel, créé avant de bloquer openpyxl
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    with pytest.raises(ValueError, match="csv"):
        read_table_file(buf.getvalue(), "comptes.xlsx")
    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    next(r for r in at.radio if r.label == "Source des comptes").set_value("Saisie ou import Excel")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
