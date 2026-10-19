"""Prix simulés (mouvement brownien géométrique) : tests et démos hors-ligne."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_prices(
    n_days: int = 1500,
    n_assets: int = 4,
    mu: float = 0.07,
    sigma: float = 0.20,
    seed: int = 42,
    start: str = "2015-01-01",
) -> pd.DataFrame:
    """Simule des prix journaliers indépendants, reproductibles via `seed`."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    shocks = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), (n_days, n_assets))
    prices = 100.0 * np.exp(np.cumsum(shocks, axis=0))
    index = pd.bdate_range(start, periods=n_days)
    return pd.DataFrame(prices, index=index, columns=[f"ASSET_{i + 1}" for i in range(n_assets)])
