import pandas as pd
import pytest

from quantlab.backtest.engine import BacktestConfig, run_backtest
from quantlab.data.synthetic import simulate_prices
from quantlab.strategies.base import Strategy
from quantlab.strategies.moving_average import MovingAverageCrossover


class BuyAndHold(Strategy):
    def target_weights(self, prices):
        return pd.DataFrame(1.0 / prices.shape[1], index=prices.index, columns=prices.columns)


def test_execution_lag_must_be_positive():
    with pytest.raises(ValueError):
        BacktestConfig(execution_lag=0)


def test_zero_costs_buy_and_hold_matches_asset():
    prices = simulate_prices(n_days=300, n_assets=1, seed=3)
    cfg = BacktestConfig(commission_bps=0, slippage_bps=0, rebalance=None)
    res = run_backtest(prices, BuyAndHold(), cfg)
    # Poids décidés à la clôture de t0, détenus dès t0 : on capte p_final / p_0.
    expected = prices.iloc[:, 0].iloc[-1] / prices.iloc[:, 0].iloc[0]
    assert res.equity.iloc[-1] == pytest.approx(expected, rel=1e-9)


def test_costs_reduce_returns():
    prices = simulate_prices(n_days=800, seed=5)
    strat = MovingAverageCrossover(10, 50)
    free = run_backtest(prices, strat, BacktestConfig(0, 0, rebalance=None))
    costly = run_backtest(prices, strat, BacktestConfig(20, 10, rebalance=None))
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]
    assert costly.costs.sum() > 0


def test_same_day_signal_cannot_capture_same_day_return():
    """Un signal calculé sur le rendement du jour t ne doit pas profiter de ce même rendement."""

    class FollowToday(Strategy):
        def target_weights(self, prices):
            return (prices.pct_change() > 0).astype(float) / prices.shape[1]

    prices = simulate_prices(n_days=1500, n_assets=1, seed=11)
    res = run_backtest(prices, FollowToday(), BacktestConfig(0, 0, rebalance=None))
    # Avec look-ahead, ce signal gagnerait systématiquement ; ici il reste modeste.
    assert res.equity.iloc[-1] < 3.0


def test_weights_are_lagged():
    prices = simulate_prices(n_days=120, n_assets=2, seed=2)
    strat = MovingAverageCrossover(5, 20)
    res = run_backtest(prices, strat, BacktestConfig(rebalance=None))
    target = strat.target_weights(prices)
    pd.testing.assert_frame_equal(res.weights.iloc[1:], target.shift(1).iloc[1:], check_freq=False)


def test_monthly_rebalance_reduces_turnover():
    prices = simulate_prices(n_days=800, seed=7)
    strat = MovingAverageCrossover(10, 50)
    daily = run_backtest(prices, strat, BacktestConfig(rebalance=None))
    monthly = run_backtest(prices, strat, BacktestConfig(rebalance="ME"))
    assert monthly.turnover.sum() <= daily.turnover.sum()


def test_ma_rejects_bad_windows():
    with pytest.raises(ValueError):
        MovingAverageCrossover(fast=200, slow=50)
