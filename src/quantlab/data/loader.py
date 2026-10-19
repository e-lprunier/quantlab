"""Chargement de prix ajustés avec cache local (parquet)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_CACHE = Path("data_cache")


def load_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
    cache_dir: Path | str = DEFAULT_CACHE,
    refresh: bool = False,
) -> pd.DataFrame:
    """Télécharge les prix ajustés via yfinance (installer l'extra `data`).

    Les données sont mises en cache pour que les backtests soient reproductibles
    et utilisables hors-ligne. `refresh=True` force un nouveau téléchargement.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{'_'.join(sorted(tickers))}_{start}_{end or 'latest'}.parquet"
    path = cache_dir / key

    if path.exists() and not refresh:
        return pd.read_parquet(path)

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Installe l'extra : pip install -e '.[data]'") from exc

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.dropna(how="all").ffill().dropna()
    prices.to_parquet(path)
    return prices
