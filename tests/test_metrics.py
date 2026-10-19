import numpy as np
import pandas as pd
import pytest

from quantlab.metrics.performance import (
    annualized_return,
    annualized_volatility,
    drawdown_series,
    max_drawdown,
    sharpe_ratio,
)


def test_max_drawdown_known_path():
    # +10 % puis -50 % : equity 1.10 -> 0.55, drawdown = -50 %
    returns = pd.Series([0.10, -0.50])
    assert max_drawdown(returns) == pytest.approx(-0.50)


def test_drawdown_is_never_positive():
    returns = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 500))
    assert (drawdown_series(returns) <= 1e-12).all()


def test_annualized_return_constant_growth():
    returns = pd.Series([0.001] * 252)
    assert annualized_return(returns, 252) == pytest.approx(1.001**252 - 1)


def test_volatility_and_sharpe_scaling():
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.normal(0.0004, 0.01, 5000))
    assert annualized_volatility(returns) == pytest.approx(returns.std(ddof=1) * np.sqrt(252))
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
    assert sharpe_ratio(returns) == pytest.approx(expected)


def test_sharpe_nan_when_no_variance():
    assert np.isnan(sharpe_ratio(pd.Series([0.001] * 50)))
