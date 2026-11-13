import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.options import (
    OptionSpec,
    binomial,
    binomial_greeks,
    bs_greeks,
    bs_price,
    compare_methods,
    exercise_probability,
    fetch_underlying,
    historical_vol,
    implied_vol,
    longstaff_schwartz,
    monte_carlo,
    parity_gap,
    price,
    price_bounds,
    sample_paths,
)

PAGE = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "views" / "5_Pricer.py"
ATM = OptionSpec(spot=100, strike=100, maturity=1, rate=0.05, vol=0.2)


# ----------------------------------------------------------------------------- Black-Scholes


def test_textbook_values():
    # Hull, valeurs de référence S = K = 100, T = 1, r = 5 %, sigma = 20 %
    assert float(bs_price(ATM)) == pytest.approx(10.450584, abs=1e-6)
    assert float(bs_price(ATM.with_(kind="put"))) == pytest.approx(5.573526, abs=1e-6)
    # Hull, exemple 15.6 : S = 42, K = 40, r = 10 %, sigma = 20 %, T = 0,5
    o = OptionSpec(42, 40, 0.5, 0.10, 0.2)
    assert float(bs_price(o)) == pytest.approx(4.76, abs=0.005)
    assert float(bs_price(o.with_(kind="put"))) == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("q", [0.0, 0.03])
@pytest.mark.parametrize("k", [80.0, 100.0, 125.0])
def test_put_call_parity(q, k):
    assert abs(parity_gap(ATM.with_(strike=k, div_yield=q))) < 1e-10


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    o = ATM.with_(kind=kind, div_yield=0.02)
    g = bs_greeks(o)
    h = 1e-3

    def p(**kw):
        return float(bs_price(o.with_(**kw)))

    assert g.delta == pytest.approx((p(spot=100 + h) - p(spot=100 - h)) / (2 * h), rel=1e-5)
    gamma_fd = (p(spot=100 + h) - 2 * p() + p(spot=100 - h)) / h**2
    assert g.gamma == pytest.approx(gamma_fd, rel=1e-3)
    assert g.vega == pytest.approx((p(vol=0.2 + h) - p(vol=0.2 - h)) / (2 * h) / 100, rel=1e-5)
    assert g.rho == pytest.approx((p(rate=0.05 + h) - p(rate=0.05 - h)) / (2 * h) / 100, rel=1e-5)
    theta_fd = -(p(maturity=1 + h) - p(maturity=1 - h)) / (2 * h) / 365
    assert g.theta == pytest.approx(theta_fd, rel=1e-4)


def test_vectorized_and_expiry():
    spots = np.array([80.0, 100.0, 120.0])
    vec = bs_price(ATM, spots)
    assert vec.shape == (3,)
    assert vec[1] == pytest.approx(float(bs_price(ATM)))
    exp = ATM.with_(maturity=0)
    assert float(bs_price(exp, 120.0)) == 20 and float(bs_price(exp, 80.0)) == 0
    assert bs_greeks(exp, 120.0).delta == 1 and bs_greeks(exp.with_(kind="put"), 80.0).delta == -1


def test_exercise_probability():
    assert exercise_probability(ATM) == pytest.approx(0.5596, abs=1e-3)  # N(d2)
    assert exercise_probability(ATM.with_(kind="put")) == pytest.approx(1 - 0.5596, abs=1e-3)


# ----------------------------------------------------------------------------- arbre


@pytest.mark.parametrize("kind", ["call", "put"])
def test_binomial_converges_to_black_scholes(kind):
    o = ATM.with_(kind=kind, div_yield=0.01)
    assert binomial(o, 1000).price == pytest.approx(float(bs_price(o)), abs=0.01)
    tree = binomial(o, 1000)
    g = bs_greeks(o)
    assert tree.delta == pytest.approx(g.delta, abs=2e-3)
    assert tree.gamma == pytest.approx(g.gamma, rel=0.02)
    assert tree.theta == pytest.approx(g.theta, rel=0.02)


def test_american_options():
    put = ATM.with_(kind="put", style="american")
    assert binomial(put, 1000).price == pytest.approx(6.0896, abs=2e-3)  # valeur de référence
    assert binomial(put, 500).price > float(bs_price(put.with_(style="european")))
    call = ATM.with_(style="american")  # sans dividende : jamais exercé tôt
    assert binomial(call, 500).price == pytest.approx(binomial(ATM, 500).price, abs=1e-9)
    deep = put.with_(spot=60)
    assert binomial(deep, 300).price == pytest.approx(40.0, abs=1e-9)  # exercice immédiat


def test_low_volatility_fallback_tree():
    o = ATM.with_(vol=0.001)
    assert binomial(o, 300).price == pytest.approx(float(bs_price(o)), abs=1e-3)


def test_american_greeks_are_sane():
    g = binomial_greeks(ATM.with_(kind="put", style="american"), 400)
    assert -1 < g.delta < 0 and g.gamma > 0 and g.vega > 0 and g.theta < 0 and g.rho < 0


# ----------------------------------------------------------------------------- Monte-Carlo


@pytest.mark.parametrize("kind", ["call", "put"])
def test_monte_carlo_within_confidence(kind):
    o = ATM.with_(kind=kind, div_yield=0.02)
    mc = monte_carlo(o, 200_000, seed=1)
    assert abs(mc.price - float(bs_price(o))) < 4 * mc.std_error
    assert mc.std_error < 0.02
    lo, hi = mc.ci95
    assert lo < mc.price < hi


def test_longstaff_schwartz_close_to_tree():
    put = ATM.with_(kind="put", style="american")
    lsm = longstaff_schwartz(put, 60_000, 50, seed=3)
    assert lsm.price == pytest.approx(binomial(put, 1000).price, abs=0.06)
    assert lsm.price > float(bs_price(put.with_(style="european")))


def test_sample_paths_shape():
    p = sample_paths(ATM, 10, 50)
    assert p.shape == (10, 51) and (p[:, 0] == 100).all() and (p > 0).all()


# ----------------------------------------------------------------------------- volatilité implicite


@pytest.mark.parametrize("vol", [0.05, 0.2, 0.8])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_vol_roundtrip_european(vol, kind):
    o = ATM.with_(kind=kind, vol=vol, strike=110)
    assert implied_vol(float(bs_price(o)), o) == pytest.approx(vol, abs=1e-6)


def test_implied_vol_roundtrip_american():
    put = ATM.with_(kind="put", style="american", vol=0.35)
    assert implied_vol(binomial(put, 200).price, put, steps=200) == pytest.approx(0.35, abs=1e-5)


def test_implied_vol_rejects_arbitrage_prices():
    lo, hi = price_bounds(ATM)
    with pytest.raises(ValueError, match="non-arbitrage"):
        implied_vol(hi + 1, ATM)
    with pytest.raises(ValueError, match="non-arbitrage"):
        implied_vol(max(lo - 1, 0.0), ATM.with_(strike=50))
    with pytest.raises(ValueError):
        implied_vol(5.0, ATM.with_(maturity=0))


# ----------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "bad",
    [
        dict(spot=0),
        dict(strike=-1),
        dict(maturity=-0.1),
        dict(vol=0),
        dict(vol=6),
        dict(rate=2.0),
        dict(div_yield=-0.1),
        dict(kind="straddle"),
        dict(style="bermudan"),
    ],
)
def test_validation(bad):
    with pytest.raises(ValueError):
        ATM.with_(**bad).validate()


def test_compare_methods_agree():
    rows = compare_methods(ATM, 500, 100_000)
    prices = [r.price for r in rows]
    assert max(prices) - min(prices) < 0.05 and len(rows) == 3
    amer = compare_methods(ATM.with_(kind="put", style="american"), 500, 40_000)
    assert "Longstaff" in amer[2].method and amer[1].price > amer[0].price
    assert price(ATM) == pytest.approx(float(bs_price(ATM)))


# ----------------------------------------------------------------------------- marché


def test_fetch_underlying_and_hist_vol():
    idx = pd.bdate_range("2025-11-01", periods=260)
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 260))), index=idx)
    divs = pd.Series(0.0, index=idx)
    divs.iloc[100] = 2.0
    divs.iloc[230] = 1.0

    class T:
        def __init__(self, s):
            self.info = {"longName": "Démo SA", "currency": "EUR"}

        def history(self, period, auto_adjust):
            return pd.DataFrame({"Close": close, "Dividends": divs})

    u = fetch_underlying("demo.pa", ticker_factory=T)
    assert u.ticker == "DEMO.PA" and u.currency == "EUR" and u.spot == pytest.approx(close.iloc[-1])
    assert u.hist_vol == pytest.approx(0.01 * math.sqrt(252), rel=0.15)
    assert u.div_yield == pytest.approx(3.0 / close.iloc[-1])
    with pytest.raises(ValueError):
        historical_vol(close.iloc[:10])

    class Empty:
        def __init__(self, s):
            pass

        def history(self, period, auto_adjust):
            return pd.DataFrame()

    with pytest.raises(ValueError, match="aucun cours"):
        fetch_underlying("NOPE", ticker_factory=Empty)


# ----------------------------------------------------------------------------- page


def test_page_smoke_european_and_american():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {m.label: m.value for m in at.metric}
    expected = float(bs_price(OptionSpec(100, 100, 182 / 365, 0.02, 0.2)))
    assert labels["Prix de l'option"] == f"{expected:.4f}"
    assert {"Delta", "Gamma", "Vega", "Theta (par jour)", "Rho"} <= set(labels)

    exercise = next(r for r in at.radio if r.label == "Exercice")
    kind = next(r for r in at.radio if r.label == "Type")
    exercise.set_value("Américaine (à tout moment)")
    kind.set_value("Put (droit de vendre)")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Prime d'exercice anticipé" in c.value for c in at.caption)


def test_page_reports_invalid_input():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    vol = next(n for n in at.number_input if n.label == "Volatilité (%)")
    vol.set_value(0.1)
    days = next(n for n in at.number_input if n.label == "Échéance (jours calendaires)")
    days.set_value(0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
