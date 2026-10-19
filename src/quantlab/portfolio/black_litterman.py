"""Modèle de Black-Litterman : rendements d'équilibre + vues de l'investisseur."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AbsoluteView:
    """« L'actif `asset` rapportera `q` (annualisé) »."""

    asset: str
    q: float
    confidence: float = 0.5


@dataclass(frozen=True)
class RelativeView:
    """« Les actifs `long` surperformeront les actifs `short` de `q` (annualisé) ».

    Plusieurs actifs d'un même côté sont pondérés à poids égaux.
    """

    long: tuple[str, ...] | str
    short: tuple[str, ...] | str
    q: float
    confidence: float = 0.5


View = AbsoluteView | RelativeView


@dataclass
class BLPosterior:
    mu: pd.Series  # rendements espérés a posteriori
    cov: pd.DataFrame  # covariance a posteriori (Σ + M)
    prior_mu: pd.Series  # rendements d'équilibre implicites π


def implied_equilibrium_returns(
    cov: pd.DataFrame, market_weights: pd.Series, risk_aversion: float = 2.5
) -> pd.Series:
    """π = δ Σ w_marché : rendements qui rendraient les poids du marché optimaux."""
    w = market_weights.reindex(cov.index)
    if w.isna().any():
        raise ValueError("market_weights doit couvrir tous les actifs de cov")
    w = w / w.sum()
    pi = risk_aversion * cov.to_numpy() @ w.to_numpy()
    return pd.Series(pi, index=cov.index, name="implied_return")


def _as_tuple(x) -> tuple[str, ...]:
    return (x,) if isinstance(x, str) else tuple(x)


def build_views(assets: pd.Index, views: list[View]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convertit une liste de vues en matrices (P, Q, confiances)."""
    p = np.zeros((len(views), len(assets)))
    q = np.zeros(len(views))
    conf = np.zeros(len(views))
    for k, view in enumerate(views):
        if not 0.0 < view.confidence <= 1.0:
            raise ValueError("confidence doit être dans ]0, 1]")
        if isinstance(view, AbsoluteView):
            legs = {view.asset: 1.0}
        else:
            longs, shorts = _as_tuple(view.long), _as_tuple(view.short)
            legs = {a: 1.0 / len(longs) for a in longs}
            legs.update({a: -1.0 / len(shorts) for a in shorts})
        for asset, weight in legs.items():
            if asset not in assets:
                raise ValueError(f"Actif inconnu dans une vue : {asset}")
            p[k, assets.get_loc(asset)] = weight
        q[k] = view.q
        conf[k] = view.confidence
    return p, q, conf


def black_litterman_posterior(
    cov: pd.DataFrame,
    market_weights: pd.Series,
    views: list[View],
    tau: float = 0.05,
    risk_aversion: float = 2.5,
    omega: np.ndarray | None = None,
) -> BLPosterior:
    """Rendements et covariance a posteriori de Black-Litterman.

    μ_BL = π + τΣP' (PτΣP' + Ω)⁻¹ (Q - Pπ)        Σ_BL = Σ + τΣ - τΣP'(PτΣP' + Ω)⁻¹PτΣ

    `cov` est la covariance des rendements annualisés. Si `omega` n'est pas fourni, la
    variance de chaque vue vaut (1-c)/c · pτΣp' où c est la confiance de la vue (heuristique :
    c→1 impose la vue, c→0 l'ignore). `tau` mesure l'incertitude sur le prior (0.01-0.1).
    """
    pi = implied_equilibrium_returns(cov, market_weights, risk_aversion)
    sigma = cov.to_numpy(dtype=float)
    tau_sigma = tau * sigma

    if not views:
        return BLPosterior(pi, cov + pd.DataFrame(tau_sigma, cov.index, cov.columns), pi)

    p, q, conf = build_views(cov.index, views)
    view_var = np.einsum("ki,ij,kj->k", p, tau_sigma, p)
    if omega is None:
        omega = np.diag(view_var * (1.0 - conf) / conf)

    a = p @ tau_sigma @ p.T + omega
    gain = tau_sigma @ p.T @ np.linalg.inv(a)
    mu = pi.to_numpy() + gain @ (q - p @ pi.to_numpy())
    m = tau_sigma - gain @ p @ tau_sigma
    post_cov = pd.DataFrame(sigma + (m + m.T) / 2.0, index=cov.index, columns=cov.columns)
    return BLPosterior(pd.Series(mu, index=cov.index, name="posterior_return"), post_cov, pi)


def black_litterman_weights(
    cov: pd.DataFrame,
    market_weights: pd.Series,
    views: list[View],
    tau: float = 0.05,
    risk_aversion: float = 2.5,
    long_only: bool = True,
    max_weight: float | None = None,
    use_posterior_covariance: bool = False,
) -> pd.Series:
    """Poids optimaux (utilité moyenne-variance) avec les rendements a posteriori.

    Par défaut l'optimisation utilise Σ (convention de He & Litterman) : sans vue, on
    retrouve exactement les poids de marché. `use_posterior_covariance=True` utilise
    Σ + M, qui intègre l'incertitude d'estimation mais éloigne légèrement du marché.
    """
    from quantlab.portfolio.optimizers import utility_max

    post = black_litterman_posterior(cov, market_weights, views, tau, risk_aversion)
    risk_matrix = post.cov if use_posterior_covariance else cov
    return utility_max(post.mu, risk_matrix, risk_aversion, long_only, max_weight)
