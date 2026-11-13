"""Synthèse « football field » : fourchettes de valeur des fonds propres par méthode."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.valuation.financials import CompanyFinancials
from quantlab.valuation.multiples import MultipleRange


@dataclass(frozen=True)
class Range:
    method: str
    low: float  # valeur des fonds propres
    mid: float
    high: float
    detail: str


def to_equity(ev: float, fin: CompanyFinancials, illiquidity: float = 0.0) -> float:
    eq = ev - fin.net_debt - fin.minorities
    return eq * (1 - illiquidity) if eq > 0 else eq


def football_field(
    fin: CompanyFinancials,
    dcf_ev: float,
    sens: pd.DataFrame | None,
    comps: list[MultipleRange],
    deals: list[MultipleRange],
    lbo_low_high: tuple[float, float] | None,
    illiquidity: float = 0.0,
) -> list[Range]:
    out: list[Range] = []
    if sens is not None:
        vals = sens.to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out.append(
                Range(
                    "DCF",
                    to_equity(float(np.min(vals)), fin, illiquidity),
                    to_equity(dcf_ev, fin, illiquidity),
                    to_equity(float(np.max(vals)), fin, illiquidity),
                    "WACC et croissance à l'infini ± 1 point",
                )
            )
    for r in comps:
        out.append(
            Range(
                f"Comparables {r.metric}",
                to_equity(r.ev_low, fin, illiquidity),
                to_equity(r.ev_mid, fin, illiquidity),
                to_equity(r.ev_high, fin, illiquidity),
                f"{r.n} comparables, {r.q1:.1f}x à {r.q3:.1f}x (médiane {r.median:.1f}x)",
            )
        )
    for r in deals:
        out.append(
            Range(
                f"Transactions {r.metric}",
                to_equity(r.ev_low, fin, illiquidity),
                to_equity(r.ev_mid, fin, illiquidity),
                to_equity(r.ev_high, fin, illiquidity),
                f"{r.n} transactions, {r.q1:.1f}x à {r.q3:.1f}x",
            )
        )
    if lbo_low_high and all(math.isfinite(x) for x in lbo_low_high):
        lo, hi = lbo_low_high
        out.append(
            Range(
                "LBO (prix payable par un fonds)",
                to_equity(lo, fin, illiquidity),
                to_equity(0.5 * (lo + hi), fin, illiquidity),
                to_equity(hi, fin, illiquidity),
                "TRI visé de 25 % (bas) à 20 % (haut)",
            )
        )
    if fin.listed and all(math.isfinite(x) for x in (fin.low_52w, fin.high_52w, fin.shares)):
        out.append(
            Range(
                "Cours de Bourse (52 semaines)",
                fin.low_52w * fin.shares,
                fin.price * fin.shares if math.isfinite(fin.price) else math.nan,
                fin.high_52w * fin.shares,
                "Plus bas et plus haut sur un an",
            )
        )
    return out


def central_value(ranges: list[Range]) -> tuple[float, float]:
    """Fourchette centrale : médiane des bas et des hauts des méthodes fondamentales."""
    core = [r for r in ranges if not r.method.startswith("Cours de Bourse")]
    if not core:
        return math.nan, math.nan
    return float(np.median([r.low for r in core])), float(np.median([r.high for r in core]))
