"""Pricing d'options sur actions : Black-Scholes-Merton, arbre binomial, Monte-Carlo.

Conventions :
- `T` en années, `r`, `sigma`, `q` (rendement du dividende) en décimal (0,05 = 5 %), continus.
- Grecques « par unité » : delta (par 1 € de sous-jacent), gamma, vega (par 1 point de volatilité,
  soit +0,01), theta (par jour calendaire), rho (par 1 point de taux, soit +0,01).
- Européenne : exercice à l'échéance seulement. Américaine : exercice possible à tout moment
  (arbre binomial de Cox-Ross-Rubinstein, et Longstaff-Schwartz en Monte-Carlo).

Les trois méthodes se vérifient entre elles : pour une option européenne, l'arbre et le
Monte-Carlo doivent converger vers la formule fermée de Black-Scholes.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

Kind = Literal["call", "put"]
Style = Literal["european", "american"]
SQRT2 = math.sqrt(2.0)


def ncdf(x):
    """Fonction de répartition de la loi normale (scalaire ou tableau)."""
    x = np.asarray(x, dtype=float)
    try:
        from scipy.special import ndtr

        return ndtr(x)
    except ImportError:  # pragma: no cover - repli sans scipy
        return 0.5 * (1.0 + np.vectorize(math.erf)(x / SQRT2))


def npdf(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class OptionSpec:
    spot: float
    strike: float
    maturity: float  # années
    rate: float = 0.0
    vol: float = 0.2
    div_yield: float = 0.0
    kind: Kind = "call"
    style: Style = "european"

    def validate(self) -> OptionSpec:
        if not self.spot > 0:
            raise ValueError("Le cours du sous-jacent doit être strictement positif.")
        if not self.strike > 0:
            raise ValueError("Le prix d'exercice doit être strictement positif.")
        if not self.maturity >= 0:
            raise ValueError("L'échéance ne peut pas être négative.")
        if not self.vol > 0:
            raise ValueError("La volatilité doit être strictement positive.")
        if self.vol > 5:
            raise ValueError("Volatilité irréaliste (au-delà de 500 %).")
        if not -0.2 <= self.rate <= 1:
            raise ValueError("Taux sans risque hors de la plage acceptée (-20 % à 100 %).")
        if not 0 <= self.div_yield <= 1:
            raise ValueError("Rendement du dividende hors de la plage acceptée (0 à 100 %).")
        if self.kind not in ("call", "put"):
            raise ValueError("Type d'option inconnu : 'call' ou 'put'.")
        if self.style not in ("european", "american"):
            raise ValueError("Style d'option inconnu : 'european' ou 'american'.")
        return self

    def with_(self, **kw) -> OptionSpec:
        return replace(self, **kw)


def intrinsic(spot, strike: float, kind: Kind):
    s = np.asarray(spot, dtype=float)
    return np.maximum(s - strike, 0.0) if kind == "call" else np.maximum(strike - s, 0.0)


# ----------------------------------------------------------------------------- Black-Scholes


def _d1d2(spot, strike, maturity, rate, vol, div_yield):
    s = np.asarray(spot, dtype=float)
    vs = vol * math.sqrt(maturity)
    d1 = (np.log(s / strike) + (rate - div_yield + 0.5 * vol * vol) * maturity) / vs
    return d1, d1 - vs


def bs_price(o: OptionSpec, spot=None):
    """Prix Black-Scholes-Merton d'une option européenne (vectorisé sur `spot`)."""
    o.validate()
    s = np.asarray(o.spot if spot is None else spot, dtype=float)
    if o.maturity == 0:
        return intrinsic(s, o.strike, o.kind)
    d1, d2 = _d1d2(s, o.strike, o.maturity, o.rate, o.vol, o.div_yield)
    dq, dr = math.exp(-o.div_yield * o.maturity), math.exp(-o.rate * o.maturity)
    if o.kind == "call":
        return s * dq * ncdf(d1) - o.strike * dr * ncdf(d2)
    return o.strike * dr * ncdf(-d2) - s * dq * ncdf(-d1)


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float  # par point de volatilité
    theta: float  # par jour
    rho: float  # par point de taux

    def scaled(self, k: float) -> Greeks:
        return Greeks(*(k * v for v in (self.delta, self.gamma, self.vega, self.theta, self.rho)))


def bs_greeks(o: OptionSpec, spot=None) -> Greeks:
    """Grecques analytiques (européenne). Vectorisé si `spot` est un tableau."""
    o.validate()
    s = np.asarray(o.spot if spot is None else spot, dtype=float)
    if o.maturity == 0:
        itm = (s > o.strike) if o.kind == "call" else (s < o.strike)
        delta = np.where(itm, 1.0 if o.kind == "call" else -1.0, 0.0)
        z = np.zeros_like(s)
        return Greeks(_f(delta), _f(z), _f(z), _f(z), _f(z))
    t, sq = o.maturity, math.sqrt(o.maturity)
    d1, d2 = _d1d2(s, o.strike, t, o.rate, o.vol, o.div_yield)
    dq, dr = math.exp(-o.div_yield * t), math.exp(-o.rate * t)
    pdf1 = npdf(d1)
    gamma = dq * pdf1 / (s * o.vol * sq)
    vega = s * dq * pdf1 * sq / 100
    common = -s * dq * pdf1 * o.vol / (2 * sq)
    if o.kind == "call":
        delta = dq * ncdf(d1)
        theta = common - o.rate * o.strike * dr * ncdf(d2) + o.div_yield * s * dq * ncdf(d1)
        rho = o.strike * t * dr * ncdf(d2) / 100
    else:
        delta = dq * (ncdf(d1) - 1)
        theta = common + o.rate * o.strike * dr * ncdf(-d2) - o.div_yield * s * dq * ncdf(-d1)
        rho = -o.strike * t * dr * ncdf(-d2) / 100
    return Greeks(_f(delta), _f(gamma), _f(vega), _f(theta / 365), _f(rho))


def _f(x):
    x = np.asarray(x, dtype=float)
    return float(x) if x.ndim == 0 else x


def exercise_probability(o: OptionSpec) -> float:
    """Probabilité (risque-neutre) de finir dans la monnaie : N(d2) pour un call."""
    o.validate()
    if o.maturity == 0:
        return float(intrinsic(o.spot, o.strike, o.kind) > 0)
    _, d2 = _d1d2(o.spot, o.strike, o.maturity, o.rate, o.vol, o.div_yield)
    return float(ncdf(d2) if o.kind == "call" else ncdf(-d2))


def parity_gap(o: OptionSpec) -> float:
    """Écart à la parité call-put (doit être ~0) : C - P - (S e^-qT - K e^-rT)."""
    c = float(bs_price(o.with_(kind="call")))
    p = float(bs_price(o.with_(kind="put")))
    fwd = o.spot * math.exp(-o.div_yield * o.maturity) - o.strike * math.exp(-o.rate * o.maturity)
    return c - p - fwd


# ----------------------------------------------------------------------------- arbre binomial


@dataclass(frozen=True)
class TreeResult:
    price: float
    delta: float
    gamma: float
    theta: float  # par jour


def binomial(o: OptionSpec, steps: int = 500) -> TreeResult:
    """Arbre de Cox-Ross-Rubinstein (européenne ou américaine) + delta, gamma, theta de l'arbre.

    Bascule sur un arbre de Jarrow-Rudd si la volatilité est trop faible pour Cox-Ross-Rubinstein.
    """
    o.validate()
    if steps < 3:
        raise ValueError("L'arbre binomial demande au moins 3 pas.")
    if o.maturity == 0:
        g = bs_greeks(o)
        return TreeResult(float(intrinsic(o.spot, o.strike, o.kind)), g.delta, 0.0, 0.0)
    dt = o.maturity / steps
    growth = math.exp((o.rate - o.div_yield) * dt)
    u = math.exp(o.vol * math.sqrt(dt))
    d = 1 / u
    p = (growth - d) / (u - d)
    if not 0 < p < 1:
        # Volatilité très faible face au taux : arbre de Jarrow-Rudd (centré sur la dérive),
        # toujours stable.
        mu = (o.rate - o.div_yield - 0.5 * o.vol**2) * dt
        u, d = math.exp(mu + o.vol * math.sqrt(dt)), math.exp(mu - o.vol * math.sqrt(dt))
        p = (growth - d) / (u - d)
    disc = math.exp(-o.rate * dt)
    american = o.style == "american"
    j = np.arange(steps + 1)
    values = intrinsic(o.spot * u ** (steps - j) * d**j, o.strike, o.kind)
    saved: dict[int, np.ndarray] = {}
    for n in range(steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            jn = np.arange(n + 1)
            nodes = o.spot * u ** (n - jn) * d**jn
            values = np.maximum(values, intrinsic(nodes, o.strike, o.kind))
        if n <= 2:
            saved[n] = values.copy()
    v1, v2 = saved[1], saved[2]
    s1 = o.spot * np.array([u, d])
    s2 = o.spot * np.array([u * u, u * d, d * d])
    delta = (v1[0] - v1[1]) / (s1[0] - s1[1])
    du = (v2[0] - v2[1]) / (s2[0] - s2[1])
    dd = (v2[1] - v2[2]) / (s2[1] - s2[2])
    gamma = (du - dd) / (0.5 * (s2[0] - s2[2]))
    theta = (v2[1] - saved[0][0]) / (2 * dt) / 365
    return TreeResult(float(saved[0][0]), float(delta), float(gamma), float(theta))


def binomial_greeks(o: OptionSpec, steps: int = 500) -> Greeks:
    """Grecques d'une option (y compris américaine) : delta/gamma/theta de l'arbre, vega/rho
    par différences finies centrées."""
    base = binomial(o, steps)
    hv, hr = 0.01, 0.01
    vega = (
        (
            binomial(o.with_(vol=o.vol + hv), steps).price
            - binomial(o.with_(vol=max(o.vol - hv, 1e-4)), steps).price
        )
        / (2 * hv)
        / 100
    )
    rho = (
        (
            binomial(o.with_(rate=o.rate + hr), steps).price
            - binomial(o.with_(rate=o.rate - hr), steps).price
        )
        / (2 * hr)
        / 100
    )
    return Greeks(base.delta, base.gamma, vega, base.theta, rho)


# ----------------------------------------------------------------------------- Monte-Carlo


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


def monte_carlo(o: OptionSpec, n_paths: int = 100_000, seed: int = 42) -> MCResult:
    """Européenne : tirage du cours final (variables antithétiques + variable de contrôle)."""
    o.validate()
    if n_paths < 100:
        raise ValueError("Le Monte-Carlo demande au moins 100 simulations.")
    if o.maturity == 0:
        return MCResult(float(intrinsic(o.spot, o.strike, o.kind)), 0.0)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths // 2)
    z = np.concatenate([z, -z])
    t = o.maturity
    st = o.spot * np.exp((o.rate - o.div_yield - 0.5 * o.vol**2) * t + o.vol * math.sqrt(t) * z)
    disc = math.exp(-o.rate * t)
    pay = disc * intrinsic(st, o.strike, o.kind)
    # Variable de contrôle : le cours final actualisé, d'espérance connue S e^{-qT}.
    ctrl = disc * st
    cov = np.cov(pay, ctrl)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
    adj = pay - beta * (ctrl - o.spot * math.exp(-o.div_yield * t))
    # Erreur type sur les paires antithétiques (indépendantes entre elles).
    half = len(adj) // 2
    pairs = 0.5 * (adj[:half] + adj[half:])
    return MCResult(float(adj.mean()), float(pairs.std(ddof=1) / math.sqrt(half)))


def longstaff_schwartz(
    o: OptionSpec, n_paths: int = 40_000, steps: int = 50, seed: int = 42
) -> MCResult:
    """Américaine : Monte-Carlo de Longstaff-Schwartz (régression polynomiale de degré 2)."""
    o.validate()
    if o.maturity == 0:
        return MCResult(float(intrinsic(o.spot, o.strike, o.kind)), 0.0)
    rng = np.random.default_rng(seed)
    dt = o.maturity / steps
    half = n_paths // 2
    z = rng.standard_normal((half, steps))
    z = np.vstack([z, -z])
    inc = (o.rate - o.div_yield - 0.5 * o.vol**2) * dt + o.vol * math.sqrt(dt) * z
    paths = o.spot * np.exp(np.cumsum(inc, axis=1))
    disc = math.exp(-o.rate * dt)
    cash = intrinsic(paths[:, -1], o.strike, o.kind)
    for k in range(steps - 2, -1, -1):
        cash *= disc
        s = paths[:, k]
        ex = intrinsic(s, o.strike, o.kind)
        itm = ex > 0
        if itm.sum() > 10:
            x = s[itm] / o.strike
            basis = np.column_stack([np.ones_like(x), x, x * x])
            coef, *_ = np.linalg.lstsq(basis, cash[itm], rcond=None)
            cont = basis @ coef
            exercise = ex[itm] > cont
            idx = np.flatnonzero(itm)[exercise]
            cash[idx] = ex[idx]
    cash *= disc
    eu = max(float(intrinsic(o.spot, o.strike, o.kind)), 0.0)
    price = max(float(cash.mean()), eu)
    pairs = 0.5 * (cash[:half] + cash[half:])
    return MCResult(price, float(pairs.std(ddof=1) / math.sqrt(half)))


def sample_paths(o: OptionSpec, n_paths: int = 60, steps: int = 120, seed: int = 7) -> np.ndarray:
    """Quelques trajectoires du sous-jacent pour l'illustration, (n_paths, steps + 1)."""
    o.validate()
    rng = np.random.default_rng(seed)
    dt = max(o.maturity, 1e-9) / steps
    inc = (o.rate - o.div_yield - 0.5 * o.vol**2) * dt + o.vol * math.sqrt(
        dt
    ) * rng.standard_normal((n_paths, steps))
    return o.spot * np.exp(np.hstack([np.zeros((n_paths, 1)), np.cumsum(inc, axis=1)]))


# ----------------------------------------------------------------------------- prix de référence


def price(o: OptionSpec, steps: int = 500) -> float:
    """Prix de référence : Black-Scholes (européenne) ou arbre binomial (américaine)."""
    return float(bs_price(o)) if o.style == "european" else binomial(o, steps).price


def greeks(o: OptionSpec, steps: int = 500) -> Greeks:
    return bs_greeks(o) if o.style == "european" else binomial_greeks(o, steps)


# ----------------------------------------------------------------------------- volatilité implicite


def price_bounds(o: OptionSpec) -> tuple[float, float]:
    """Bornes de non-arbitrage (européenne ; l'américaine vaut au moins l'intrinsèque)."""
    dq, dr = math.exp(-o.div_yield * o.maturity), math.exp(-o.rate * o.maturity)
    if o.kind == "call":
        lo, hi = max(o.spot * dq - o.strike * dr, 0.0), o.spot * dq
    else:
        lo, hi = max(o.strike * dr - o.spot * dq, 0.0), o.strike * dr
    if o.style == "american":
        lo = max(lo, float(intrinsic(o.spot, o.strike, o.kind)))
        hi = o.spot if o.kind == "call" else o.strike
    return lo, hi


def implied_vol(market_price: float, o: OptionSpec, tol: float = 1e-7, steps: int = 200) -> float:
    """Volatilité qui redonne le prix de marché (bissection sécurisée + Newton)."""
    o.validate()
    if o.maturity <= 0:
        raise ValueError("Pas de volatilité implicite à l'échéance (T = 0).")
    lo_p, hi_p = price_bounds(o)
    if not lo_p < market_price < hi_p:
        raise ValueError(
            f"Prix hors des bornes de non-arbitrage ({lo_p:.4f} ; {hi_p:.4f}) : "
            "aucune volatilité ne le justifie."
        )

    def f(v: float) -> float:
        return price(o.with_(vol=v), steps) - market_price

    lo, hi = 1e-4, 5.0
    flo, fhi = f(lo), f(hi)
    if flo > 0 or fhi < 0:
        raise ValueError("Volatilité implicite introuvable entre 0,01 % et 500 %.")
    v = 0.3
    for _ in range(100):
        fv = f(v)
        if abs(fv) < tol:
            return v
        if fv > 0:
            hi = v
        else:
            lo = v
        vega = greeks(o.with_(vol=v), steps).vega * 100 if o.style == "european" else 0.0
        newton = v - fv / vega if vega > 1e-10 else None
        v = newton if newton is not None and lo < newton < hi else 0.5 * (lo + hi)
        if hi - lo < tol:
            return 0.5 * (lo + hi)
    return v


# ----------------------------------------------------------------------------- comparaison


@dataclass(frozen=True)
class MethodRow:
    method: str
    price: float
    std_error: float | None
    millis: float
    note: str


def compare_methods(
    o: OptionSpec, steps: int = 500, n_paths: int = 100_000, seed: int = 42
) -> list[MethodRow]:
    rows = []

    def timed(fn):
        t0 = time.perf_counter()
        out = fn()
        return out, (time.perf_counter() - t0) * 1000

    bs, ms = timed(lambda: float(bs_price(o.with_(style="european"))))
    note = (
        "Formule exacte"
        if o.style == "european"
        else "Européenne équivalente (sans exercice anticipé)"
    )
    rows.append(MethodRow("Black-Scholes", bs, None, ms, note))
    tr, ms = timed(lambda: binomial(o, steps).price)
    rows.append(MethodRow(f"Arbre binomial ({steps} pas)", tr, None, ms, "Cox-Ross-Rubinstein"))
    if o.style == "european":
        mc, ms = timed(lambda: monte_carlo(o, n_paths, seed))
        rows.append(
            MethodRow(
                f"Monte-Carlo ({n_paths:,} tirages)".replace(",", " "),
                mc.price,
                mc.std_error,
                ms,
                "Antithétique + variable de contrôle",
            )
        )
    else:
        n = min(n_paths, 40_000)
        mc, ms = timed(lambda: longstaff_schwartz(o, n, 50, seed))
        rows.append(
            MethodRow(
                f"Longstaff-Schwartz ({n:,} tirages)".replace(",", " "),
                mc.price,
                mc.std_error,
                ms,
                "Monte-Carlo pour l'exercice anticipé",
            )
        )
    return rows
