"""Optimiseurs de portefeuille : variance minimale, max-Sharpe, frontière, risk parity.

Convention : `mu` et `cov` sont dans la même unité de temps (par ex. annualisés) et les
poids sont retournés dans une `pd.Series` indexée comme `cov`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _bounds(n: int, long_only: bool, max_weight: float | None):
    lower = 0.0 if long_only else -1.0
    upper = 1.0 if max_weight is None else max_weight
    if upper * n < 1.0 - 1e-12:
        raise ValueError("max_weight trop faible : impossible d'être investi à 100 %")
    return [(lower, upper)] * n


def _solve(fun, jac, x0, bounds, constraints) -> np.ndarray:
    res = minimize(
        fun,
        x0,
        jac=jac,
        bounds=bounds,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not res.success:
        raise RuntimeError(f"Optimisation non convergée : {res.message}")
    return res.x


def _as_series(w: np.ndarray, index: pd.Index) -> pd.Series:
    w = np.where(np.abs(w) < 1e-10, 0.0, w)
    return pd.Series(w, index=index, name="weight")


def min_variance(
    cov: pd.DataFrame, long_only: bool = True, max_weight: float | None = None
) -> pd.Series:
    """Portefeuille de variance minimale, pleinement investi (somme des poids = 1)."""
    sigma = cov.to_numpy(dtype=float)
    n = len(sigma)
    w = _solve(
        lambda w: w @ sigma @ w,
        lambda w: 2.0 * sigma @ w,
        np.full(n, 1.0 / n),
        _bounds(n, long_only, max_weight),
        [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
    )
    return _as_series(w, cov.index)


def max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
    max_weight: float | None = None,
) -> pd.Series:
    """Portefeuille tangent : maximise (mu'w - rf) / sqrt(w' Σ w).

    Attention : les rendements espérés historiques sont très bruités ; ce portefeuille
    est le plus sensible aux erreurs d'estimation (d'où l'intérêt de Black-Litterman).
    """
    m = mu.reindex(cov.index).to_numpy(dtype=float)
    sigma = cov.to_numpy(dtype=float)
    n = len(m)

    def neg_sharpe(w):
        vol = np.sqrt(max(w @ sigma @ w, 1e-16))
        return -(m @ w - risk_free_rate) / vol

    w = _solve(
        neg_sharpe,
        None,
        np.full(n, 1.0 / n),
        _bounds(n, long_only, max_weight),
        [{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
    )
    return _as_series(w, cov.index)


def utility_max(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_aversion: float = 2.5,
    long_only: bool = True,
    max_weight: float | None = None,
) -> pd.Series:
    """Maximise l'utilité moyenne-variance mu'w - (δ/2) w'Σw, pleinement investi.

    C'est le problème dont les poids du marché sont la solution quand `mu` est le
    rendement d'équilibre implicite (cf. Black-Litterman).
    """
    m = mu.reindex(cov.index).to_numpy(dtype=float)
    sigma = cov.to_numpy(dtype=float)
    n = len(m)
    w = _solve(
        lambda w: -(m @ w) + 0.5 * risk_aversion * w @ sigma @ w,
        lambda w: -m + risk_aversion * sigma @ w,
        np.full(n, 1.0 / n),
        _bounds(n, long_only, max_weight),
        [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
    )
    return _as_series(w, cov.index)


def efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    n_points: int = 30,
    long_only: bool = True,
    max_weight: float | None = None,
) -> pd.DataFrame:
    """Frontière efficiente : pour chaque rendement cible, la variance minimale.

    Retourne un DataFrame avec les colonnes `return`, `volatility` puis un poids par actif.
    """
    m = mu.reindex(cov.index).to_numpy(dtype=float)
    sigma = cov.to_numpy(dtype=float)
    n = len(m)
    bounds = _bounds(n, long_only, max_weight)

    w_min = min_variance(cov, long_only, max_weight).to_numpy()
    lo = float(m @ w_min)
    # Rendement maximal atteignable : meilleur actif (long only), sinon borné à la main.
    hi = float(m.max()) if long_only and max_weight is None else float(m.max() * 0.999)
    targets = np.linspace(lo, hi, n_points)

    rows = []
    for target in targets:
        w = _solve(
            lambda w: w @ sigma @ w,
            lambda w: 2.0 * sigma @ w,
            w_min,
            bounds,
            [
                {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)},
                {"type": "eq", "fun": lambda w, t=target: m @ w - t, "jac": lambda w: m},
            ],
        )
        rows.append([float(m @ w), float(np.sqrt(w @ sigma @ w)), *w])
    return pd.DataFrame(rows, columns=["return", "volatility", *cov.index])


def risk_parity(cov: pd.DataFrame) -> pd.Series:
    """Risk parity (equal risk contribution), long only.

    Résout min 0.5 w'Σw - (1/n) Σ log(w_i), problème convexe dont la solution, une fois
    normalisée, égalise les contributions au risque de chaque actif.
    """
    sigma = cov.to_numpy(dtype=float)
    n = len(sigma)
    w = _solve(
        lambda w: 0.5 * w @ sigma @ w - np.log(w).sum() / n,
        lambda w: sigma @ w - 1.0 / (n * w),
        np.full(n, 1.0 / n),
        [(1e-10, None)] * n,
        [],
    )
    return _as_series(w / w.sum(), cov.index)


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Part du risque total portée par chaque actif (somme = 1)."""
    w = weights.reindex(cov.index).to_numpy(dtype=float)
    sigma = cov.to_numpy(dtype=float)
    marginal = sigma @ w
    contrib = w * marginal / (w @ sigma @ w)
    return pd.Series(contrib, index=cov.index, name="risk_contribution")
