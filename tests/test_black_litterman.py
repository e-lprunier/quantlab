import numpy as np
import pandas as pd
import pytest

from quantlab.backtest.engine import BacktestConfig, run_backtest
from quantlab.data.synthetic import simulate_prices
from quantlab.portfolio import (
    AbsoluteView,
    BlackLittermanPortfolio,
    RelativeView,
    black_litterman_posterior,
    black_litterman_weights,
    implied_equilibrium_returns,
    utility_max,
)

ASSETS = ["A", "B", "C", "D"]


@pytest.fixture
def cov():
    vols = np.array([0.15, 0.20, 0.25, 0.18])
    corr = np.full((4, 4), 0.3)
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(np.outer(vols, vols) * corr, index=ASSETS, columns=ASSETS)


@pytest.fixture
def mkt():
    return pd.Series([0.4, 0.3, 0.2, 0.1], index=ASSETS)


def test_reverse_optimization_round_trip(cov, mkt):
    """Les poids de marché sont optimaux pour les rendements d'équilibre implicites."""
    pi = implied_equilibrium_returns(cov, mkt, risk_aversion=2.5)
    w = utility_max(pi, cov, risk_aversion=2.5)
    np.testing.assert_allclose(w.to_numpy(), mkt.to_numpy(), atol=1e-5)


def test_no_views_returns_prior(cov, mkt):
    post = black_litterman_posterior(cov, mkt, [])
    pd.testing.assert_series_equal(post.mu, post.prior_mu)
    w = black_litterman_weights(cov, mkt, [])
    np.testing.assert_allclose(w.to_numpy(), mkt.to_numpy(), atol=1e-4)


def test_certain_absolute_view_is_imposed(cov, mkt):
    post = black_litterman_posterior(cov, mkt, [AbsoluteView("B", 0.12, confidence=1.0)])
    assert post.mu["B"] == pytest.approx(0.12, abs=1e-9)


def test_low_confidence_view_is_nearly_ignored(cov, mkt):
    view = AbsoluteView("B", 0.30, confidence=1e-8)
    post = black_litterman_posterior(cov, mkt, [view])
    np.testing.assert_allclose(post.mu.to_numpy(), post.prior_mu.to_numpy(), atol=1e-6)


def test_relative_view_spread_and_tilt(cov, mkt):
    view = RelativeView(long="D", short=("A", "B"), q=0.05, confidence=1.0)
    post = black_litterman_posterior(cov, mkt, [view])
    spread = post.mu["D"] - 0.5 * (post.mu["A"] + post.mu["B"])
    assert spread == pytest.approx(0.05, abs=1e-9)

    w = black_litterman_weights(cov, mkt, [view])
    assert w.sum() == pytest.approx(1.0)
    assert w["D"] > mkt["D"]  # la vue haussière sur D augmente son poids


def test_posterior_covariance_dominates_prior(cov, mkt):
    views = [AbsoluteView("A", 0.1, 0.6), RelativeView("C", "D", 0.02, 0.4)]
    post = black_litterman_posterior(cov, mkt, views)
    diff = post.cov.to_numpy() - cov.to_numpy()
    assert np.linalg.eigvalsh(diff).min() > -1e-12


def test_more_confidence_moves_posterior_closer_to_view(cov, mkt):
    low = black_litterman_posterior(cov, mkt, [AbsoluteView("C", 0.20, 0.2)]).mu["C"]
    high = black_litterman_posterior(cov, mkt, [AbsoluteView("C", 0.20, 0.9)]).mu["C"]
    assert abs(high - 0.20) < abs(low - 0.20)


def test_invalid_views_rejected(cov, mkt):
    with pytest.raises(ValueError):
        black_litterman_posterior(cov, mkt, [AbsoluteView("ZZZ", 0.1)])
    with pytest.raises(ValueError):
        black_litterman_posterior(cov, mkt, [AbsoluteView("A", 0.1, confidence=0.0)])


def test_strategy_without_views_is_equal_weight():
    prices = simulate_prices(n_days=400, n_assets=4, seed=6)
    strat = BlackLittermanPortfolio(lambda window: [], lookback=100)
    w = strat.target_weights(prices)
    np.testing.assert_allclose(w.iloc[-1].to_numpy(), 0.25, atol=1e-4)
    assert (w.iloc[:100] == 0).all().all()


def test_strategy_views_fn_sees_only_past_and_runs_in_engine():
    prices = simulate_prices(n_days=500, n_assets=4, seed=10)
    seen_last_dates = []

    def views_fn(window):
        seen_last_dates.append(window.index[-1])
        best = window.mean().idxmax()
        return [AbsoluteView(best, 0.15, 0.5)]

    strat = BlackLittermanPortfolio(views_fn, lookback=100)
    full = strat.target_weights(prices)
    truncated = BlackLittermanPortfolio(views_fn, lookback=100).target_weights(prices.iloc[:300])
    pd.testing.assert_frame_equal(full.iloc[:300], truncated, check_freq=False, atol=1e-8)

    res = run_backtest(prices, strat, BacktestConfig())
    assert np.isfinite(res.equity.iloc[-1])
    assert res.weights.sum(axis=1).max() <= 1.0 + 1e-6
