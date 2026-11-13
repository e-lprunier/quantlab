"""Indicateurs techniques classiques et score technique /100.

Score technique, pensé pour un investisseur PEA (horizon de quelques mois) :
- Tendance /40 : cours > moyenne 200 j (15), moyenne 50 j > 200 j (10), momentum 12-1 > 0 (15).
  C'est la partie la mieux étayée par les études (momentum, suivi de tendance).
- Momentum MACD /20 : MACD au-dessus de son signal (10), MACD positif (10).
- Timing /30 : RSI (15), position dans les bandes de Bollinger (10), stochastique (5).
  Un repli (RSI 30-50, bas des bandes) dans une tendance haussière = bon point d'entrée.
  Dans une tendance baissière, ces points sont divisés par deux (couteau qui tombe).
- Volume /10 : part du volume échangé les jours de hausse sur 20 jours.

Fibonacci et supports/résistances tracés à la main sont volontairement exclus : peu de preuves
qu'ils fonctionnent et beaucoup de subjectivité. On affiche seulement le plus bas/haut 60 jours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """RSI de Wilder (0-100). > 70 suracheté, < 30 survendu."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + gain / loss)
    return out.where(loss != 0, 100.0).where(gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n).std(ddof=0)
    upper, lower = mid + k * sd, mid - k * sd
    width = (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {"mid": mid, "upper": upper, "lower": lower, "pct_b": (close - lower) / width}
    )


def stochastic(
    high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14, d: int = 3
) -> pd.DataFrame:
    ll, hh = low.rolling(n).min(), high.rolling(n).max()
    k = 100 * (close - ll) / (hh - ll).replace(0, np.nan)
    return pd.DataFrame({"k": k, "d": k.rolling(d).mean()})


def up_volume_share(close: pd.Series, volume: pd.Series, n: int = 20) -> float:
    """Part du volume échangé les jours de hausse sur les n derniers jours (0-1)."""
    up = close.diff() > 0
    v = volume.iloc[-n:]
    total = float(v.sum())
    return float(v[up.iloc[-n:]].sum()) / total if total > 0 else math.nan


@dataclass
class TechnicalReport:
    price: float
    ma50: float
    ma200: float
    above_ma200: bool
    golden_cross: bool  # moyenne 50 j au-dessus de la 200 j
    momentum_12_1: float
    momentum_6m: float
    rsi: float
    macd_bullish: bool
    macd_positive: bool
    pct_b: float
    stoch_k: float
    up_volume: float
    support_60d: float
    resistance_60d: float
    score: int
    signal: str  # "Bon moment" | "Neutre" | "Attendre"
    components: dict[str, tuple[float, int]] = field(default_factory=dict)  # nom -> (pts, max)


def _rsi_points(r: float) -> float:
    if math.isnan(r):
        return 7.5
    if 30 <= r < 50:
        return 15  # repli sain
    if r < 30:
        return 12  # survendu
    if r < 70:
        return 8
    return 0  # suracheté


def _pctb_points(b: float) -> float:
    if math.isnan(b):
        return 5
    if b < 0.2:
        return 10
    if b < 0.5:
        return 7
    if b < 0.8:
        return 4
    return 0


def technical_report(
    close: pd.Series,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
    volume: pd.Series | None = None,
) -> TechnicalReport | None:
    """Analyse technique sur un historique quotidien (au moins 200 séances)."""
    c = close.dropna()
    if len(c) < 200:
        return None
    h = high.reindex(c.index).fillna(c) if high is not None else c
    lo = low.reindex(c.index).fillna(c) if low is not None else c

    price = float(c.iloc[-1])
    ma50, ma200 = float(sma(c, 50).iloc[-1]), float(sma(c, 200).iloc[-1])
    above, golden = price > ma200, ma50 > ma200
    mom12 = float(c.iloc[-22] / c.iloc[-253] - 1) if len(c) >= 253 else math.nan
    mom6 = float(c.iloc[-1] / c.iloc[-127] - 1)
    r = float(rsi(c).iloc[-1])
    m = macd(c).iloc[-1]
    b = float(bollinger(c)["pct_b"].iloc[-1])
    k = float(stochastic(h, lo, c)["k"].iloc[-1])
    upv = up_volume_share(c, volume.reindex(c.index)) if volume is not None else math.nan

    trend = 15 * above + 10 * golden + (7.5 if math.isnan(mom12) else 15 * (mom12 > 0))
    mom = 10 * (m["macd"] > m["signal"]) + 10 * (m["macd"] > 0)
    timing = _rsi_points(r) + _pctb_points(b) + (2.5 if math.isnan(k) else 5 * (k < 20))
    if not above:
        timing /= 2
    vol = 5 if math.isnan(upv) else (10 if upv > 0.55 else 5 if upv >= 0.45 else 0)

    score = int(round(trend + mom + timing + vol))
    signal = "Bon moment" if score >= 65 else "Neutre" if score >= 40 else "Attendre"
    return TechnicalReport(
        price=price,
        ma50=ma50,
        ma200=ma200,
        above_ma200=bool(above),
        golden_cross=bool(golden),
        momentum_12_1=mom12,
        momentum_6m=mom6,
        rsi=r,
        macd_bullish=bool(m["macd"] > m["signal"]),
        macd_positive=bool(m["macd"] > 0),
        pct_b=b,
        stoch_k=k,
        up_volume=upv,
        support_60d=float(lo.iloc[-60:].min()),
        resistance_60d=float(h.iloc[-60:].max()),
        score=score,
        signal=signal,
        components={
            "Tendance (moyennes mobiles, momentum)": (trend, 40),
            "Momentum (MACD)": (mom, 20),
            "Timing (RSI, Bollinger, stochastique)": (timing, 30),
            "Volume": (vol, 10),
        },
    )
