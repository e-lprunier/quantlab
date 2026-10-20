import sys
import types

import pandas as pd
import pytest

from quantlab.data.loader import load_prices


def fake_yfinance(frame: pd.DataFrame):
    module = types.ModuleType("yfinance")
    module.download = lambda *args, **kwargs: frame
    return module


def test_empty_download_raises_and_is_not_cached(tmp_path, monkeypatch):
    empty = pd.DataFrame(columns=pd.MultiIndex.from_product([["Close"], ["SPY", "TLT"]]))
    monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance(empty))
    with pytest.raises(ValueError, match="Aucune donnée"):
        load_prices(["SPY", "TLT"], "2024-01-01", cache_dir=tmp_path)
    assert list(tmp_path.glob("*.parquet")) == []  # rien n'est mis en cache


def test_download_is_cached_then_served_offline(tmp_path, monkeypatch):
    idx = pd.bdate_range("2024-01-01", periods=5)
    cols = pd.MultiIndex.from_product([["Close"], ["SPY", "TLT"]])
    raw = pd.DataFrame([[100.0 + i, 90.0 + i] for i in range(5)], index=idx, columns=cols)
    monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance(raw))
    first = load_prices(["SPY", "TLT"], "2024-01-01", cache_dir=tmp_path)
    assert first.shape == (5, 2)

    # Deuxième appel : le cache est utilisé, yfinance n'est plus sollicité.
    monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance(pd.DataFrame()))
    second = load_prices(["SPY", "TLT"], "2024-01-01", cache_dir=tmp_path)
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def test_previously_poisoned_empty_cache_is_ignored(tmp_path, monkeypatch):
    pd.DataFrame(columns=["SPY"]).to_parquet(tmp_path / "SPY_2024-01-01_latest.parquet")
    idx = pd.bdate_range("2024-01-01", periods=3)
    raw = pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=idx)
    monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance(raw))
    out = load_prices(["SPY"], "2024-01-01", cache_dir=tmp_path)
    assert out.shape == (3, 1)
