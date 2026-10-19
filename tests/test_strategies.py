import numpy as np
import pandas as pd
import pytest

from quantlab.backtest.engine import BacktestConfig, run_backtest
from quantlab.data.synthetic import simulate_prices
from quantlab.strategies import Momentum, Value
from quantlab.strategies.ranking import quantile_weights


def test_quantile_weights_long_only_sums_to_one():
    scores = pd.DataFrame([[1.0, 5.0, 3.0, 2.0]], columns=list("ABCD"))
    w = quantile_weights(scores, quantile=0.5)
    assert w.iloc[0].sum() == pytest.approx(1.0)
    assert w.iloc[0]["B"] == pytest.approx(0.5) and w.iloc[0]["C"] == pytest.approx(0.5)


def test_quantile_weights_long_short_is_neutral():
    scores = pd.DataFrame([[1.0, 5.0, 3.0, 2.0]], columns=list("ABCD"))
    w = quantile_weights(scores, quantile=0.25, long_short=True).iloc[0]
    assert w.sum() == pytest.approx(0.0)
    assert w["B"] == pytest.approx(0.5) and w["A"] == pytest.approx(-0.5)


def test_quantile_weights_ignores_nan_and_empty_rows():
    scores = pd.DataFrame([[np.nan, np.nan], [1.0, np.nan]], columns=["A", "B"])
    w = quantile_weights(scores, quantile=1.0)
    assert (w.iloc[0] == 0).all()
    assert w.iloc[1]["A"] == pytest.approx(1.0) and w.iloc[1]["B"] == 0


def test_momentum_picks_past_winner():
    idx = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.DataFrame(
        {
            "WIN": 100 * np.exp(np.linspace(0, 0.8, 300)),
            "FLAT": 100.0,
            "LOSE": 100 * np.exp(np.linspace(0, -0.5, 300)),
        },
        index=idx,
    )
    w = Momentum(quantile=0.34).target_weights(prices)
    last = w.iloc[-1]
    assert last["WIN"] == pytest.approx(1.0)
    assert last["FLAT"] == 0 and last["LOSE"] == 0
    assert (w.iloc[:252] == 0).all().all()  # pas de signal sans historique complet


def test_momentum_has_no_lookahead():
    prices = simulate_prices(n_days=600, n_assets=5, seed=9)
    strat = Momentum()
    full = strat.target_weights(prices)
    truncated = strat.target_weights(prices.iloc[:400])
    pd.testing.assert_frame_equal(full.iloc[:400], truncated, check_freq=False)


def test_momentum_rejects_bad_windows():
    with pytest.raises(ValueError):
        Momentum(lookback=20, skip=21)


def test_value_respects_publication_lag():
    prices = simulate_prices(n_days=200, n_assets=2, seed=4)
    scores = pd.DataFrame(
        {"ASSET_1": [1.0, 9.0], "ASSET_2": [5.0, 2.0]},
        index=[prices.index[10], prices.index[100]],
    )
    strat = Value(scores, publication_lag=20, quantile=0.5)
    w = strat.target_weights(prices)
    # Avant t=30 aucun score n'est publié ; entre 30 et 119 ASSET_2 est le moins cher.
    assert (w.iloc[:30] == 0).all().all()
    assert w.iloc[50]["ASSET_2"] == pytest.approx(1.0)
    # Le nouveau score du jour 100 n'est visible qu'à partir du jour 120.
    assert w.iloc[119]["ASSET_2"] == pytest.approx(1.0)
    assert w.iloc[120]["ASSET_1"] == pytest.approx(1.0)


def test_strategies_run_in_engine():
    prices = simulate_prices(n_days=700, n_assets=6, seed=21)
    res = run_backtest(prices, Momentum(), BacktestConfig())
    assert np.isfinite(res.equity.iloc[-1])
    assert res.weights.abs().sum(axis=1).max() <= 1.0 + 1e-9
