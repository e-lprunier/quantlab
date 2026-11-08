"""Scénarios futurs d'une stratégie par bootstrap par blocs (pas des prédictions)."""

from quantlab.scenarios.simulation import (
    HORIZONS,
    DriftMode,
    ScenarioSummary,
    fan_percentiles,
    simulate_equity_paths,
    summarize_horizon,
    trim_warmup,
)

__all__ = [
    "HORIZONS",
    "DriftMode",
    "ScenarioSummary",
    "fan_percentiles",
    "simulate_equity_paths",
    "summarize_horizon",
    "trim_warmup",
]
