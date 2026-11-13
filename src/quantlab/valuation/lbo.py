"""LBO simplifié : quel prix un fonds de private equity peut-il payer ?

Le fonds finance l'achat avec de la dette (un multiple de l'EBITDA) et des fonds propres. La dette
est remboursée chaque année avec le cash disponible ; à la sortie, l'entreprise est revendue à un
multiple d'EBITDA. Le TRI (taux de rendement interne) du fonds dépend du prix payé à l'entrée :
on cherche le prix maximal compatible avec le TRI visé (souvent 20 à 25 %).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from quantlab.valuation.dcf import DCFResult


@dataclass(frozen=True)
class LBOAssumptions:
    leverage: float = 4.0  # dette d'acquisition en multiple d'EBITDA
    interest_rate: float = 0.07
    years: int = 5
    exit_multiple: float = 8.0
    fees_pct: float = 0.02  # frais de transaction, en % de la valeur d'entreprise
    tax_rate: float = 0.25
    cash_sweep: float = 1.0  # part du cash disponible affectée au remboursement


@dataclass
class LBOResult:
    entry_ev: float
    debt: float
    equity_in: float
    exit_ev: float
    exit_debt: float
    equity_out: float
    irr: float
    moic: float
    schedule: pd.DataFrame


def run_lbo(entry_ev: float, dcf: DCFResult, ebitda0: float, a: LBOAssumptions) -> LBOResult:
    """Simule le LBO en reprenant l'EBITDA, le capex et le BFR projetés par le DCF."""
    proj = dcf.projection.T
    if len(proj) < a.years:
        raise ValueError("La projection du DCF est plus courte que la durée du LBO.")
    debt = a.leverage * ebitda0
    equity_in = entry_ev * (1 + a.fees_pct) - debt
    if equity_in <= 0:
        raise ValueError("Prix d'entrée trop bas : la dette suffirait à tout financer.")
    rows = []
    for t in range(a.years):
        r = proj.iloc[t]
        interest = debt * a.interest_rate
        ebt = r["EBIT"] - interest
        tax = max(ebt, 0.0) * a.tax_rate
        fcf = r["EBITDA"] - r["Capex"] - r["Hausse du BFR"] - interest - tax
        repay = min(max(fcf * a.cash_sweep, 0.0), debt)
        debt -= repay
        rows.append(
            {
                "Année": int(proj.index[t]),
                "EBITDA": r["EBITDA"],
                "Intérêts": interest,
                "Impôt": tax,
                "Cash disponible": fcf,
                "Remboursement": repay,
                "Dette restante": debt,
            }
        )
    exit_ebitda = proj.iloc[a.years - 1]["EBITDA"]
    exit_ev = exit_ebitda * a.exit_multiple
    equity_out = exit_ev - debt
    moic = equity_out / equity_in
    irr = moic ** (1 / a.years) - 1 if moic > 0 else -1.0
    return LBOResult(
        entry_ev,
        a.leverage * ebitda0,
        equity_in,
        exit_ev,
        debt,
        equity_out,
        irr,
        moic,
        pd.DataFrame(rows).set_index("Année").T,
    )


def max_entry_ev(target_irr: float, dcf: DCFResult, ebitda0: float, a: LBOAssumptions) -> float:
    """Valeur d'entreprise maximale payable pour atteindre le TRI visé (bissection)."""
    lo = a.leverage * ebitda0 / (1 + a.fees_pct) * 1.0001 + 1e-6
    hi = max(ebitda0 * 60, lo * 2)

    def irr_at(ev: float) -> float:
        return run_lbo(ev, dcf, ebitda0, a).irr

    if irr_at(lo) < target_irr:
        return math.nan  # même au prix plancher, le TRI n'est pas atteint
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if irr_at(mid) >= target_irr:
            lo = mid
        else:
            hi = mid
        if hi - lo < max(1.0, ebitda0 * 1e-6):
            break
    return lo
