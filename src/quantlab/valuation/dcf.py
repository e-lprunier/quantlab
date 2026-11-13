"""DCF de banque d'affaires : WACC, projection des flux, valeur terminale, fonds propres.

Flux disponible pour l'entreprise (FCFF) = EBIT x (1 - impôt) + amortissements - capex
- hausse du BFR. Actualisation au WACC (convention de milieu d'année par défaut), valeur terminale
par croissance perpétuelle (Gordon-Shapiro) ou par multiple de sortie d'EBITDA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from quantlab.valuation.financials import CompanyFinancials


@dataclass(frozen=True)
class WACCInputs:
    risk_free: float = 0.03
    equity_premium: float = 0.055
    beta: float = 1.0
    size_premium: float = 0.0
    cost_of_debt: float = 0.045  # avant impôt
    debt_weight: float = 0.20  # D / (D + E) cible
    tax_rate: float = 0.25

    @property
    def cost_of_equity(self) -> float:
        return self.risk_free + self.beta * self.equity_premium + self.size_premium

    @property
    def wacc(self) -> float:
        w = min(max(self.debt_weight, 0.0), 0.9)
        return (1 - w) * self.cost_of_equity + w * self.cost_of_debt * (1 - self.tax_rate)


def size_premium_for(value: float) -> float:
    """Prime de taille indicative selon la valeur (petites sociétés plus risquées)."""
    if math.isnan(value) or value <= 0:
        return 0.03
    if value < 50e6:
        return 0.04
    if value < 250e6:
        return 0.03
    if value < 1e9:
        return 0.02
    if value < 5e9:
        return 0.01
    return 0.0


def default_wacc(fin: CompanyFinancials, peer_beta: float = math.nan) -> WACCInputs:
    beta = fin.beta if not math.isnan(fin.beta) and 0.2 < fin.beta < 3 else peer_beta
    if math.isnan(beta) or not 0.2 < beta < 3:
        beta = 1.0
    kd = math.nan
    if fin.total_debt > 0 and not math.isnan(fin.interest_expense):
        kd = fin.interest_expense / fin.total_debt
    kd = 0.045 if math.isnan(kd) else min(max(kd, 0.02), 0.10)
    if fin.listed and not math.isnan(fin.market_cap) and fin.market_cap > 0:
        w = fin.total_debt / (fin.total_debt + fin.market_cap)
        size_ref = fin.market_cap
    else:
        w = 0.25
        size_ref = fin.last("ebitda") * 7  # ordre de grandeur de la valeur d'une PME
    return WACCInputs(
        beta=round(beta, 2),
        size_premium=size_premium_for(size_ref),
        cost_of_debt=round(kd, 4),
        debt_weight=round(min(max(w, 0.0), 0.6), 3),
        tax_rate=fin.tax_rate,
    )


@dataclass(frozen=True)
class DCFAssumptions:
    years: int = 5
    growth_start: float = 0.05
    terminal_growth: float = 0.02
    ebitda_margin: float = 0.15
    da_pct: float = 0.04
    capex_pct: float = 0.05
    nwc_pct_of_growth: float = 0.10  # hausse du BFR = x % de la hausse du CA
    tax_rate: float = 0.25
    terminal_method: str = "gordon"  # "gordon" | "exit_multiple"
    exit_multiple: float = 8.0
    mid_year: bool = True

    def with_(self, **kw) -> DCFAssumptions:
        return replace(self, **kw)


def _avg_ratio(num: list[float], den: list[float], last_n: int = 3) -> float:
    pairs = [(a, b) for a, b in zip(num, den) if not (math.isnan(a) or math.isnan(b)) and b > 0]
    pairs = pairs[-last_n:]
    return float(np.mean([a / b for a, b in pairs])) if pairs else math.nan


def default_assumptions(fin: CompanyFinancials, terminal_growth: float = 0.02) -> DCFAssumptions:
    """Hypothèses de départ tirées de l'historique (à ajuster par l'utilisateur)."""
    rev = [r for r in fin.revenue if not math.isnan(r) and r > 0]
    if len(rev) >= 2:
        n = min(3, len(rev) - 1)
        cagr = (rev[-1] / rev[-1 - n]) ** (1 / n) - 1
    else:
        cagr = 0.03
    margin = _avg_ratio(fin.ebitda, fin.revenue)
    da = _avg_ratio(fin.da, fin.revenue)
    capex = _avg_ratio(fin.capex, fin.revenue)
    d_rev = np.diff([r for r in fin.revenue if not math.isnan(r)])
    d_nwc = [x for x in fin.delta_nwc[1:] if not math.isnan(x)]
    nwc = (
        float(np.clip(np.sum(d_nwc[-3:]) / np.sum(d_rev[-3:]), 0.0, 0.3))
        if len(d_rev) and np.sum(d_rev[-3:]) > 0 and d_nwc
        else 0.10
    )
    return DCFAssumptions(
        growth_start=round(float(np.clip(cagr, -0.05, 0.15)), 4),
        terminal_growth=terminal_growth,
        ebitda_margin=round(
            float(np.clip(margin, -0.2, 0.7)) if not math.isnan(margin) else 0.15, 4
        ),
        da_pct=round(float(np.clip(da, 0, 0.3)) if not math.isnan(da) else 0.04, 4),
        capex_pct=round(float(np.clip(capex, 0, 0.4)) if not math.isnan(capex) else 0.05, 4),
        nwc_pct_of_growth=round(nwc, 4),
        tax_rate=fin.tax_rate,
    )


@dataclass
class DCFResult:
    projection: pd.DataFrame  # lignes = postes, colonnes = années
    wacc: float
    pv_flows: float
    terminal_value: float
    pv_terminal: float
    enterprise_value: float
    implied_exit_multiple: float
    implied_perpetual_growth: float

    @property
    def terminal_share(self) -> float:
        return self.pv_terminal / self.enterprise_value if self.enterprise_value else math.nan


def run_dcf(fin: CompanyFinancials, a: DCFAssumptions, wacc: float) -> DCFResult:
    if a.years < 1 or a.years > 15:
        raise ValueError("L'horizon de projection doit être entre 1 et 15 ans.")
    if a.terminal_method == "gordon" and wacc <= a.terminal_growth + 0.005:
        raise ValueError(
            "Le WACC doit dépasser la croissance à l'infini d'au moins 0,5 point, sinon la valeur "
            "terminale est infinie."
        )
    if wacc <= 0:
        raise ValueError("Le WACC doit être positif.")
    rev0 = fin.last("revenue")
    base_year = fin.years[-1]
    growth = np.linspace(a.growth_start, a.terminal_growth, a.years)  # convergence progressive
    rows = []
    prev = rev0
    for t in range(1, a.years + 1):
        rev = prev * (1 + growth[t - 1])
        ebitda = a.ebitda_margin * rev
        da = a.da_pct * rev
        ebit = ebitda - da
        tax = max(ebit, 0.0) * a.tax_rate
        capex = a.capex_pct * rev
        dnwc = a.nwc_pct_of_growth * (rev - prev)
        fcff = ebit - tax + da - capex - dnwc
        disc = (1 + wacc) ** -(t - 0.5 if a.mid_year else t)
        rows.append(
            {
                "Année": base_year + t,
                "Croissance du CA": growth[t - 1],
                "Chiffre d'affaires": rev,
                "EBITDA": ebitda,
                "Amortissements": da,
                "EBIT": ebit,
                "Impôt sur l'EBIT": tax,
                "Capex": capex,
                "Hausse du BFR": dnwc,
                "Flux disponible (FCFF)": fcff,
                "Facteur d'actualisation": disc,
                "Flux actualisé": fcff * disc,
            }
        )
        prev = rev
    proj = pd.DataFrame(rows).set_index("Année")
    last = proj.iloc[-1]
    if a.terminal_method == "gordon":
        tv = last["Flux disponible (FCFF)"] * (1 + a.terminal_growth) / (wacc - a.terminal_growth)
    else:
        tv = last["EBITDA"] * a.exit_multiple
    pv_tv = tv * (1 + wacc) ** -a.years
    pv_flows = float(proj["Flux actualisé"].sum())
    ev = pv_flows + pv_tv
    fcf_n = last["Flux disponible (FCFF)"]
    implied_mult = tv / last["EBITDA"] if last["EBITDA"] > 0 else math.nan
    implied_g = (tv * wacc - fcf_n) / (tv + fcf_n) if tv + fcf_n != 0 else math.nan
    return DCFResult(
        proj.T,
        wacc,
        pv_flows,
        float(tv),
        float(pv_tv),
        float(ev),
        float(implied_mult),
        float(implied_g),
    )


def sensitivity(
    fin: CompanyFinancials,
    a: DCFAssumptions,
    wacc: float,
    wacc_steps: tuple[float, ...] = (-0.01, -0.005, 0.0, 0.005, 0.01),
    second_steps: tuple[float, ...] = (-0.01, -0.005, 0.0, 0.005, 0.01),
) -> pd.DataFrame:
    """Valeur d'entreprise selon le WACC (lignes) et la croissance à l'infini ou le multiple de
    sortie (colonnes). NaN quand la combinaison n'a pas de sens (WACC <= croissance)."""
    out = {}
    for d2 in second_steps:
        col = {}
        if a.terminal_method == "gordon":
            aa = a.with_(terminal_growth=a.terminal_growth + d2)
            label = f"{aa.terminal_growth:.1%}"
        else:
            aa = a.with_(exit_multiple=a.exit_multiple * (1 + 10 * d2))
            label = f"{aa.exit_multiple:.1f}x"
        for d1 in wacc_steps:
            w = wacc + d1
            try:
                col[f"{w:.2%}"] = run_dcf(fin, aa, w).enterprise_value
            except ValueError:
                col[f"{w:.2%}"] = math.nan
        out[label] = col
    return pd.DataFrame(out)


@dataclass(frozen=True)
class Bridge:
    enterprise_value: float
    net_debt: float
    minorities: float
    equity_value: float  # avant décote / prime
    illiquidity_discount: float
    equity_after_discount: float
    per_share: float


def equity_bridge(ev: float, fin: CompanyFinancials, illiquidity: float = 0.0) -> Bridge:
    """Valeur d'entreprise -> valeur des fonds propres (- dette nette - minoritaires)."""
    eq = ev - fin.net_debt - fin.minorities
    eq_disc = eq * (1 - illiquidity) if eq > 0 else eq
    ps = (
        eq_disc / fin.shares
        if fin.shares and not math.isnan(fin.shares) and fin.shares > 0
        else math.nan
    )
    return Bridge(ev, fin.net_debt, fin.minorities, eq, illiquidity, eq_disc, ps)
