import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.app.services import (
    DEFAULT_PARAMS,
    STRATEGY_NAMES,
    format_metrics,
    frontier_data,
    get_prices,
    make_strategy,
    metrics_table,
    run_comparison,
)
from quantlab.backtest.engine import BacktestConfig
from quantlab.data.synthetic import simulate_prices

APP = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "backtest.py"
ENTRY = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "streamlit_app.py"


def test_get_prices_simulated_is_reproducible():
    a = get_prices("Simulé", [], "2015-01-01", n_assets=3, n_days=100, seed=1)
    b = get_prices("Simulé", [], "2015-01-01", n_assets=3, n_days=100, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert a.shape == (100, 3)


def test_get_prices_requires_tickers_for_yahoo():
    with pytest.raises(ValueError):
        get_prices("Yahoo Finance", [], "2015-01-01")


def test_every_strategy_can_be_built_and_run():
    prices = simulate_prices(n_days=700, n_assets=4, seed=2)
    scores = pd.DataFrame(
        np.random.default_rng(0).uniform(size=(3, 4)),
        index=prices.index[[10, 200, 400]],
        columns=prices.columns,
    )
    selection = [{"name": n, "params": {}} for n in STRATEGY_NAMES]
    results, errors = run_comparison(prices, selection, BacktestConfig(), scores)
    assert errors == {}
    assert set(results) == set(STRATEGY_NAMES)
    table = metrics_table(results)
    assert list(table.columns) == STRATEGY_NAMES
    assert np.isfinite(table.loc["Sharpe"]).all()


def test_black_litterman_views_are_used():
    prices = simulate_prices(n_days=500, n_assets=3, seed=3)
    views = [{"asset": "ASSET_1", "q": 0.5, "confidence": 0.9}]
    flat = make_strategy("Black-Litterman", {"lookback": 100}).target_weights(prices)
    tilted = make_strategy("Black-Litterman", {"lookback": 100, "views": views}).target_weights(
        prices
    )
    assert tilted.iloc[-1]["ASSET_1"] > flat.iloc[-1]["ASSET_1"]


def test_errors_are_isolated_per_strategy():
    prices = simulate_prices(n_days=300, n_assets=3, seed=4)
    selection = [{"name": "Équi-pondéré"}, {"name": "Value (CSV)"}]  # pas de CSV fourni
    results, errors = run_comparison(prices, selection, BacktestConfig())
    assert "Équi-pondéré" in results and "Value (CSV)" in errors


def test_format_metrics_percent_and_ratio():
    prices = simulate_prices(n_days=400, n_assets=3, seed=5)
    results, _ = run_comparison(prices, [{"name": "Équi-pondéré"}], BacktestConfig())
    shown = format_metrics(metrics_table(results))
    assert shown.loc["Max drawdown", "Équi-pondéré"].endswith("%")
    assert "%" not in shown.loc["Sharpe", "Équi-pondéré"]


def test_frontier_data_contents():
    prices = simulate_prices(n_days=600, n_assets=4, seed=6)
    fd = frontier_data(prices, n_points=10)
    assert len(fd["frontier"]) == 10
    assert set(fd["special"]) == {"Équi-pondéré", "Variance minimale", "Max Sharpe"}
    assert fd["special"]["Variance minimale"]["volatility"] <= (
        fd["special"]["Équi-pondéré"]["volatility"] + 1e-9
    )


def test_default_params_cover_all_strategies():
    assert set(DEFAULT_PARAMS) == set(STRATEGY_NAMES)


def test_streamlit_app_smoke():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 5
    # On ajoute une stratégie supplémentaire et on relance.
    multiselect = at.sidebar.multiselect[0]
    multiselect.set_value(["Équi-pondéré", "Variance minimale"]).run()
    assert not at.exception, [e.value for e in at.exception]


def test_entrypoint_navigation_opens_backtest_by_default():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ENTRY), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Backtest et optimisation" in t.value for t in at.title)


def test_entrypoint_declares_tab_names():
    src = ENTRY.read_text(encoding="utf-8")
    for name in [
        "Backtest",
        "Méthode Buffett",
        "Scénarios",
        "Opportunités",
        "Pricer d'options",
        "M&A",
        "quantlab tool",
    ]:
        assert f'title="{name}"' in src
    for page in re.findall(r'"(\d_[A-Za-z_]+\.py)"', src):
        assert (ENTRY.parent / "views" / page).exists(), page
