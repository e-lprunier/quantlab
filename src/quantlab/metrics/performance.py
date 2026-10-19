"""Métriques de performance et de risque (rendements périodiques simples)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Rendement annualisé géométrique (CAGR)."""
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    growth = (1.0 + returns).prod()
    if growth <= 0:
        return -1.0
    return float(growth ** (periods_per_year / len(returns)) - 1.0)


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.dropna().std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series, periods_per_year: int = 252, risk_free_rate: float = 0.0
) -> float:
    """Sharpe annualisé ; `risk_free_rate` est un taux annuel."""
    excess = returns.dropna() - risk_free_rate / periods_per_year
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return float("nan")
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series, periods_per_year: int = 252, risk_free_rate: float = 0.0
) -> float:
    """Sortino : volatilité calculée sur les seuls rendements sous le taux sans risque."""
    excess = returns.dropna() - risk_free_rate / periods_per_year
    downside = np.sqrt((np.minimum(excess, 0.0) ** 2).mean())
    if downside == 0 or np.isnan(downside):
        return float("nan")
    return float(excess.mean() / downside * np.sqrt(periods_per_year))


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown à chaque date (valeurs <= 0)."""
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    return equity / equity.cummax() - 1.0


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min())


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return float("nan")
    return annualized_return(returns, periods_per_year) / mdd


def summary_stats(
    returns: pd.Series,
    turnover: pd.Series | None = None,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> pd.Series:
    """Tableau de métriques standard pour un flux de rendements."""
    stats = {
        "Rendement annualisé": annualized_return(returns, periods_per_year),
        "Volatilité annualisée": annualized_volatility(returns, periods_per_year),
        "Sharpe": sharpe_ratio(returns, periods_per_year, risk_free_rate),
        "Sortino": sortino_ratio(returns, periods_per_year, risk_free_rate),
        "Max drawdown": max_drawdown(returns),
        "Calmar": calmar_ratio(returns, periods_per_year),
        "Rendement cumulé": float((1.0 + returns.fillna(0.0)).prod() - 1.0),
    }
    if turnover is not None:
        stats["Turnover annuel"] = float(turnover.mean() * periods_per_year)
    return pd.Series(stats)
