import numpy as np
import pandas as pd
import pytest

from quantlab.backtest.engine import BacktestConfig, run_backtest
from quantlab.data.synthetic import simulate_prices
from quantlab.portfolio import (
    OptimizedPortfolio,
    efficient_frontier,
    ledoit_wolf,
    max_sharpe,
    min_variance,
    risk_contributions,
    risk_parity,
)


def make_cov(vols, corr=0.0):
    n = len(vols)
    c = np.full((n, n), corr)
    np.fill_diagonal(c, 1.0)
    cov = np.outer(vols, vols) * c
    names = [f"A{i}" for i in range(n)]
    return pd.DataFrame(cov, index=names, columns=names)


def random_returns(n=250, p=5, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(p, p)) * 0.01
    data = rng.normal(size=(n, p)) @ a + 0.0003
    return pd.DataFrame(data, columns=[f"A{i}" for i in range(p)])


# --- Covariance -----------------------------------------------------------------------------


def test_ledoit_wolf_matches_sklearn():
    sklearn_cov = pytest.importorskip("sklearn.covariance")
    returns = random_returns(n=120, p=8, seed=1)
    cov, shrink = ledoit_wolf(returns)
    ref = sklearn_cov.LedoitWolf().fit(returns.to_numpy())
    n = len(returns)
    assert shrink == pytest.approx(ref.shrinkage_, rel=1e-6)
    np.testing.assert_allclose(cov.to_numpy() * (n - 1) / n, ref.covariance_, rtol=1e-8)


def test_ledoit_wolf_is_positive_definite_even_with_few_observations():
    returns = random_returns(n=20, p=30, seed=2)  # plus d'actifs que d'observations
    cov, shrink = ledoit_wolf(returns)
    assert 0.0 <= shrink <= 1.0
    assert np.linalg.eigvalsh(cov.to_numpy()).min() > 0


# --- Optimiseurs ----------------------------------------------------------------------------


def test_min_variance_diagonal_is_inverse_variance():
    cov = make_cov([0.1, 0.2, 0.4])
    w = min_variance(cov)
    inv = 1 / np.diag(cov)
    np.testing.assert_allclose(w.to_numpy(), inv / inv.sum(), atol=1e-6)


def test_min_variance_constraints():
    cov = ledoit_wolf(random_returns(seed=3))[0] * 252
    w = min_variance(cov, max_weight=0.4)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= -1e-9).all() and (w <= 0.4 + 1e-9).all()


def test_max_weight_infeasible_raises():
    with pytest.raises(ValueError):
        min_variance(make_cov([0.1, 0.2, 0.3]), max_weight=0.2)


def test_max_sharpe_beats_equal_weight_and_min_variance():
    returns = random_returns(n=500, p=5, seed=4)
    cov = returns.cov() * 252
    mu = returns.mean() * 252
    n = len(mu)

    def sharpe(w):
        w = np.asarray(w)
        return (mu.to_numpy() @ w) / np.sqrt(w @ cov.to_numpy() @ w)

    w = max_sharpe(mu, cov)
    assert w.sum() == pytest.approx(1.0)
    assert sharpe(w) >= sharpe(np.full(n, 1 / n)) - 1e-9
    assert sharpe(w) >= sharpe(min_variance(cov)) - 1e-9


def test_efficient_frontier_is_increasing_in_risk():
    returns = random_returns(n=500, p=5, seed=5)
    cov, mu = returns.cov() * 252, returns.mean() * 252
    frontier = efficient_frontier(mu, cov, n_points=15)
    assert frontier["volatility"].is_monotonic_increasing
    assert frontier["return"].is_monotonic_increasing
    weights = frontier.drop(columns=["return", "volatility"])
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)


def test_risk_parity_equalizes_risk_contributions():
    cov = make_cov([0.1, 0.2, 0.3, 0.15], corr=0.3)
    w = risk_parity(cov)
    rc = risk_contributions(w, cov)
    np.testing.assert_allclose(rc.to_numpy(), 0.25, atol=1e-5)
    assert w.sum() == pytest.approx(1.0)


def test_risk_parity_uncorrelated_is_inverse_vol():
    cov = make_cov([0.1, 0.2, 0.4])
    w = risk_parity(cov)
    inv = 1 / np.sqrt(np.diag(cov))
    np.testing.assert_allclose(w.to_numpy(), inv / inv.sum(), atol=1e-5)


# --- Intégration dans le backtester ---------------------------------------------------------


@pytest.mark.parametrize("method", ["min_variance", "risk_parity", "max_sharpe", "equal_weight"])
def test_optimized_portfolio_runs_in_engine(method):
    prices = simulate_prices(n_days=600, n_assets=4, seed=8)
    res = run_backtest(prices, OptimizedPortfolio(method, lookback=120), BacktestConfig())
    assert np.isfinite(res.equity.iloc[-1])
    sums = res.weights.sum(axis=1)
    assert sums.max() <= 1.0 + 1e-6
    assert (sums.iloc[:121] == 0).all()  # aucune position avant d'avoir assez d'historique


def test_optimized_portfolio_has_no_lookahead():
    prices = simulate_prices(n_days=500, n_assets=4, seed=12)
    strat = OptimizedPortfolio("min_variance", lookback=100)
    full = strat.target_weights(prices)
    truncated = strat.target_weights(prices.iloc[:350])
    pd.testing.assert_frame_equal(full.iloc[:350], truncated, check_freq=False, atol=1e-8)


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        OptimizedPortfolio("magic")
