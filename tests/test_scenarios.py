from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.scenarios import (
    HORIZONS,
    DriftMode,
    fan_percentiles,
    simulate_equity_paths,
    summarize_horizon,
    trim_warmup,
)

PAGE = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "pages" / "2_Scenarios.py"


def noisy(n=1500, mu=0.0004, sigma=0.01, seed=0) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(mu, sigma, n))


def test_shapes_and_reproducibility():
    r = noisy()
    a = simulate_equity_paths(r, 252, n_paths=300, seed=1)
    b = simulate_equity_paths(r, 252, n_paths=300, seed=1)
    c = simulate_equity_paths(r, 252, n_paths=300, seed=2)
    assert a.shape == (300, 252)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_constant_returns_give_identical_paths():
    r = pd.Series(np.full(500, 0.001))
    paths = simulate_equity_paths(r, 126, n_paths=50)
    assert np.allclose(paths[:, -1], 1.001**126)
    s = summarize_horizon(paths, 126)
    assert s.prob_loss == 0 and s.prob_drawdown_20 == 0
    assert s.p10 == pytest.approx(s.p90)


def test_percentiles_are_ordered_and_spread_grows_with_horizon():
    paths = simulate_equity_paths(noisy(), HORIZONS["5 ans"], n_paths=800)
    short, long_ = summarize_horizon(paths, 126), summarize_horizon(paths, 1260)
    for s in (short, long_):
        assert s.p10 <= s.p50 <= s.p90
        assert 0 <= s.prob_loss <= 1 and 0 <= s.prob_drawdown_20 <= 1
    assert (long_.p90 - long_.p10) > (short.p90 - short.p10)
    assert long_.prob_drawdown_20 > short.prob_drawdown_20  # plus de temps, plus de chances


def test_drift_modes_shift_the_outcome():
    r = noisy(mu=0.001)
    med = {
        m: summarize_horizon(simulate_equity_paths(r, 252, 1500, drift=m), 252).p50
        for m in DriftMode
    }
    assert med[DriftMode.HISTORICAL] > med[DriftMode.HALF] > med[DriftMode.ZERO]
    assert abs(med[DriftMode.ZERO]) < 0.05  # sans rendement moyen, médiane proche de 0


def test_drift_preserves_volatility():
    r = noisy(sigma=0.02)
    for m in DriftMode:
        p = simulate_equity_paths(r, 252, 2000, drift=m)
        daily = np.diff(np.log(np.concatenate([np.ones((2000, 1)), p], axis=1)), axis=1)
        assert daily.std() == pytest.approx(0.02, rel=0.1)


def test_block_bootstrap_keeps_volatility_clustering():
    """Les blocs doivent conserver l'autocorrélation de la volatilité, pas l'effacer."""
    rng = np.random.default_rng(3)
    calm = rng.normal(0, 0.003, 400)
    wild = rng.normal(0, 0.03, 400)
    r = pd.Series(np.concatenate([calm, wild] * 3))
    p = simulate_equity_paths(r, 400, 500, block_length=21)
    daily = np.abs(np.diff(p, axis=1, prepend=1.0))
    corr = np.mean([np.corrcoef(d[:-1], d[1:])[0, 1] for d in daily])
    assert corr > 0.2


def test_trim_warmup_drops_leading_zeros_only():
    r = pd.Series([0, 0, 0, 0.01, 0, -0.02, 0.0])
    t = trim_warmup(r)
    assert len(t) == 4 and t.iloc[0] == 0.01  # les zéros du milieu sont de vrais jours cash
    assert trim_warmup(pd.Series([0.0, 0.0])).empty


def test_validation_errors():
    with pytest.raises(ValueError):
        simulate_equity_paths(noisy(n=20), 126)
    with pytest.raises(ValueError):
        summarize_horizon(simulate_equity_paths(noisy(), 100, 10), 200)


def test_fan_percentiles_shape_and_order():
    paths = simulate_equity_paths(noisy(), 252, 400)
    fan = fan_percentiles(paths, 126)
    assert fan.shape == (126, 5) and list(fan.columns)[0] == "p10"
    assert (fan["p10"] <= fan["p50"]).all() and (fan["p50"] <= fan["p90"]).all()


def test_page_smoke_offline():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 3 and [t.label for t in at.tabs] == ["6 mois", "1 an", "5 ans"]
    labels = [m.label for m in at.metric]
    assert "Scénario médian" in labels and "Probabilité de perte" in labels
