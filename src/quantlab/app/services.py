"""Logique de l'interface, indépendante de Streamlit (donc testable)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quantlab.backtest.engine import BacktestConfig, BacktestResult, run_backtest
from quantlab.data.loader import load_prices
from quantlab.data.synthetic import simulate_prices
from quantlab.portfolio import (
    AbsoluteView,
    BlackLittermanPortfolio,
    OptimizedPortfolio,
    efficient_frontier,
    ledoit_wolf,
    max_sharpe,
    min_variance,
)
from quantlab.strategies import EqualWeight, Momentum, MovingAverageCrossover, Strategy, Value

PRESETS: dict[str, list[str]] = {
    "Méga-caps US": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM"],
    "CAC 40 (sélection)": ["MC.PA", "OR.PA", "TTE.PA", "SAN.PA", "AIR.PA", "BNP.PA", "SU.PA"],
    "ETF multi-classes": ["SPY", "EFA", "EEM", "TLT", "GLD", "VNQ"],
}

STRATEGY_NAMES = [
    "Équi-pondéré",
    "Moyennes mobiles",
    "Momentum 12-1",
    "Variance minimale",
    "Risk parity",
    "Max Sharpe",
    "Black-Litterman",
    "Value (CSV)",
]

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "Équi-pondéré": {},
    "Moyennes mobiles": {"fast": 50, "slow": 200},
    "Momentum 12-1": {"lookback": 252, "skip": 21, "quantile": 0.3},
    "Variance minimale": {"lookback": 252, "step": 21, "max_weight": None, "shrinkage": True},
    "Risk parity": {"lookback": 252, "step": 21, "shrinkage": True},
    "Max Sharpe": {"lookback": 252, "step": 21, "max_weight": None, "shrinkage": True},
    "Black-Litterman": {
        "lookback": 252,
        "step": 21,
        "tau": 0.05,
        "risk_aversion": 2.5,
        "max_weight": None,
        "views": [],  # liste de dicts {"asset", "q", "confidence"}
    },
    "Value (CSV)": {"publication_lag": 63, "quantile": 0.3},
}


def get_prices(
    source: str,
    tickers: list[str],
    start: str,
    end: str | None = None,
    n_assets: int = 6,
    n_days: int = 1500,
    seed: int = 42,
) -> pd.DataFrame:
    """Prix simulés (hors-ligne, reproductibles) ou téléchargés via Yahoo Finance."""
    if source == "Simulé":
        return simulate_prices(n_days=n_days, n_assets=n_assets, seed=seed, start=start)
    if not tickers:
        raise ValueError("Renseigne au moins un ticker")
    return load_prices(tickers, start=start, end=end)


def make_strategy(
    name: str, params: dict[str, Any], value_scores: pd.DataFrame | None = None
) -> Strategy:
    p = {**DEFAULT_PARAMS[name], **params}
    if name == "Équi-pondéré":
        return EqualWeight()
    if name == "Moyennes mobiles":
        return MovingAverageCrossover(int(p["fast"]), int(p["slow"]))
    if name == "Momentum 12-1":
        return Momentum(int(p["lookback"]), int(p["skip"]), float(p["quantile"]))
    if name == "Variance minimale":
        return OptimizedPortfolio(
            "min_variance", int(p["lookback"]), int(p["step"]), p["shrinkage"], p["max_weight"]
        )
    if name == "Risk parity":
        return OptimizedPortfolio(
            "risk_parity", int(p["lookback"]), int(p["step"]), p["shrinkage"]
        )
    if name == "Max Sharpe":
        return OptimizedPortfolio(
            "max_sharpe", int(p["lookback"]), int(p["step"]), p["shrinkage"], p["max_weight"]
        )
    if name == "Black-Litterman":
        views = [
            AbsoluteView(v["asset"], float(v["q"]), float(v["confidence"])) for v in p["views"]
        ]

        def views_fn(window: pd.DataFrame) -> list[AbsoluteView]:
            return [v for v in views if v.asset in window.columns]

        return BlackLittermanPortfolio(
            views_fn,
            lookback=int(p["lookback"]),
            step=int(p["step"]),
            tau=float(p["tau"]),
            risk_aversion=float(p["risk_aversion"]),
            max_weight=p["max_weight"],
        )
    if name == "Value (CSV)":
        if value_scores is None:
            raise ValueError("Charge un fichier CSV de scores value")
        return Value(value_scores, int(p["publication_lag"]), float(p["quantile"]))
    raise ValueError(f"Stratégie inconnue : {name}")


def run_comparison(
    prices: pd.DataFrame,
    selection: list[dict[str, Any]],
    config: BacktestConfig,
    value_scores: pd.DataFrame | None = None,
) -> tuple[dict[str, BacktestResult], dict[str, str]]:
    """Lance chaque stratégie ; une erreur sur l'une n'empêche pas les autres."""
    results: dict[str, BacktestResult] = {}
    errors: dict[str, str] = {}
    for item in selection:
        name = item["name"]
        try:
            strategy = make_strategy(name, item.get("params", {}), value_scores)
            results[name] = run_backtest(prices, strategy, config)
        except Exception as exc:  # noqa: BLE001 - on remonte le message à l'utilisateur
            errors[name] = str(exc)
    return results, errors


_PERCENT_ROWS = {
    "Rendement annualisé",
    "Volatilité annualisée",
    "Max drawdown",
    "Rendement cumulé",
    "Turnover annuel",
}


def metrics_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Tableau (métriques x stratégies) de valeurs numériques brutes."""
    return pd.DataFrame({name: res.stats() for name, res in results.items()})


def format_metrics(table: pd.DataFrame) -> pd.DataFrame:
    """Version lisible : pourcentages pour les rendements/risques, 2 décimales pour les ratios."""
    out = table.astype(object).copy()
    for row in table.index:
        for col in table.columns:
            v = table.loc[row, col]
            if pd.isna(v):
                out.loc[row, col] = "n/a"
            elif row in _PERCENT_ROWS:
                out.loc[row, col] = f"{v:.1%}" if row != "Turnover annuel" else f"{v:.0%}"
            else:
                out.loc[row, col] = f"{v:.2f}"
    return out


def frontier_data(prices: pd.DataFrame, n_points: int = 25, shrinkage: bool = True) -> dict:
    """Frontière efficiente long-only estimée sur tout l'échantillon (donc *in-sample*)."""
    returns = prices.pct_change().dropna()
    cov = (ledoit_wolf(returns)[0] if shrinkage else returns.cov()) * 252
    mu = returns.mean() * 252

    def point(w: pd.Series) -> dict[str, float]:
        w = w.reindex(cov.index)
        return {
            "return": float(mu @ w),
            "volatility": float(np.sqrt(w.to_numpy() @ cov.to_numpy() @ w.to_numpy())),
        }

    n = len(mu)
    return {
        "frontier": efficient_frontier(mu, cov, n_points=n_points),
        "assets": pd.DataFrame(
            {"return": mu, "volatility": pd.Series(np.sqrt(np.diag(cov)), index=cov.index)}
        ),
        "special": {
            "Équi-pondéré": point(pd.Series(1.0 / n, index=cov.index)),
            "Variance minimale": point(min_variance(cov)),
            "Max Sharpe": point(max_sharpe(mu, cov)),
        },
    }
