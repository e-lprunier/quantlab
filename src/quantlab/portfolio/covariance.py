"""Estimation de la matrice de covariance."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.cov()


def ledoit_wolf(returns: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Covariance shrinkée de Ledoit & Wolf (2004), cible = identité mise à l'échelle.

    Avec peu d'observations par rapport au nombre d'actifs, la covariance empirique est
    bruitée et les poids de Markowitz deviennent instables : le shrinkage la rapproche d'une
    cible simple. Retourne (covariance, intensité de shrinkage dans [0, 1]).
    """
    x = returns.dropna().to_numpy(dtype=float)
    n, p = x.shape
    if n < 2:
        raise ValueError("Au moins 2 observations sont nécessaires")
    x = x - x.mean(axis=0)
    s = x.T @ x / n  # covariance empirique (normalisée par n, comme dans l'article)

    m = np.trace(s) / p
    d2 = np.sum((s - m * np.eye(p)) ** 2) / p

    # b2_bar = (1/n^2) * sum_k ||x_k x_k' - S||_F^2 / p
    row_sq = np.sum(x**2, axis=1)  # x_k' x_k
    quad = np.einsum("ki,ij,kj->k", x, s, x)  # x_k' S x_k
    b2_bar = np.sum(row_sq**2 - 2.0 * quad + np.sum(s**2)) / (n**2 * p)

    b2 = min(b2_bar, d2)
    shrinkage = 0.0 if d2 == 0 else b2 / d2
    cov = shrinkage * m * np.eye(p) + (1.0 - shrinkage) * s
    cov = cov * n / (n - 1)  # retour à la convention ddof=1 de pandas
    out = pd.DataFrame(cov, index=returns.columns, columns=returns.columns)
    return out, float(shrinkage)
