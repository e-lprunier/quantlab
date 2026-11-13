import math

import numpy as np
import pandas as pd
import pytest

from quantlab.indicators import (
    bollinger,
    macd,
    rsi,
    sma,
    stochastic,
    technical_report,
    up_volume_share,
)


def walk(n=500, mu=0.0, sigma=0.012, seed=0, start=100.0) -> pd.Series:
    r = np.random.default_rng(seed).normal(mu, sigma, n)
    return pd.Series(start * np.exp(np.cumsum(r)), index=pd.bdate_range("2023-01-02", periods=n))


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    down = up[::-1].reset_index(drop=True)
    assert rsi(up).iloc[-1] == pytest.approx(100)
    assert rsi(down).iloc[-1] == pytest.approx(0)
    r = rsi(walk()).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    assert rsi(up).iloc[:13].isna().all()  # pas de valeur avant 14 séances


def test_macd_sign_follows_trend():
    assert macd(walk(mu=0.003, sigma=0.001)).iloc[-1]["macd"] > 0
    assert macd(walk(mu=-0.003, sigma=0.001)).iloc[-1]["macd"] < 0


def test_bollinger_contains_price_most_of_the_time():
    c = walk(1000)
    bb = bollinger(c).dropna()
    inside = ((c.loc[bb.index] >= bb["lower"]) & (c.loc[bb.index] <= bb["upper"])).mean()
    assert inside > 0.85
    assert (bb["upper"] >= bb["mid"]).all() and (bb["mid"] >= bb["lower"]).all()


def test_stochastic_at_new_high_is_100():
    c = pd.Series(np.arange(1, 40, dtype=float))
    assert stochastic(c, c, c)["k"].iloc[-1] == pytest.approx(100)


def test_up_volume_share():
    close = pd.Series([10, 11, 10, 11, 12], dtype=float)
    vol = pd.Series([0, 100, 50, 100, 100], dtype=float)
    assert up_volume_share(close, vol, n=4) == pytest.approx(300 / 350)


def test_report_needs_200_sessions():
    assert technical_report(walk(150)) is None


def test_uptrend_scores_higher_than_downtrend():
    up = technical_report(walk(mu=0.002, sigma=0.01, seed=3))
    down = technical_report(walk(mu=-0.002, sigma=0.01, seed=3))
    assert up.above_ma200 and up.golden_cross and up.momentum_12_1 > 0
    assert not down.above_ma200 and not down.golden_cross
    assert up.score > down.score
    assert down.signal == "Attendre"
    assert sum(p for p, _ in up.components.values()) == pytest.approx(up.score, abs=1)


def test_pullback_in_uptrend_is_good_timing():
    """Une tendance haussière suivie d'un petit repli doit avoir plus de points de timing."""
    base = walk(400, mu=0.002, sigma=0.008, seed=5)
    pullback = pd.concat(
        [
            base,
            pd.Series(
                base.iloc[-1] * np.cumprod(np.full(8, 0.985)),
                index=pd.bdate_range(base.index[-1] + pd.Timedelta(days=1), periods=8),
            ),
        ]
    )
    t_up, t_pb = technical_report(base), technical_report(pullback)
    assert t_pb.above_ma200
    assert (
        t_pb.components["Timing (RSI, Bollinger, stochastique)"][0]
        > t_up.components["Timing (RSI, Bollinger, stochastique)"][0]
    )


def test_volume_is_optional():
    c = walk()
    t = technical_report(c)
    assert math.isnan(t.up_volume) and t.components["Volume"][0] == 5
    assert sma(c, 50).iloc[-1] == pytest.approx(t.ma50)
