"""Méthode Buffett en 3 tests + vraie valeur, indépendante de la source de données.

Test 1 BÉNÉFICES : l'entreprise gagne-t-elle de l'argent tous les ans ?
Test 2 CASH      : free cash flow positif chaque année ?
Test 3 DETTE     : ses résultats paient-ils ses intérêts ? (EBIT / charges d'intérêts)
Prix             : P/B = capitalisation / (actifs - dettes).
Vraie valeur     : cash futur actualisé - dette nette, par action.

Score /100 : 20 pts par test (10 si « attention »), 40 pts pour la marge de sécurité.
Un test raté force le verdict « Éviter », quel que soit le prix.
Outil de filtrage pédagogique, pas un conseil en investissement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

MIN_YEARS = 3  # en dessous, les tests historiques ne sont pas fiables


class Status(str, Enum):
    PASS = "OK"
    WARN = "ATTENTION"
    FAIL = "ÉCHEC"
    NA = "N/A"


@dataclass
class Fundamentals:
    """Données brutes. Séries triées de l'année la plus ancienne à la plus récente.

    Les montants sont dans la devise des états financiers ; `price` est converti
    dans cette même devise par le fournisseur de données (sinon `fx_note` l'explique).
    """

    ticker: str
    name: str
    years: list[int]
    net_income: list[float]
    free_cash_flow: list[float]
    ebit: list[float]
    interest_expense: list[float]  # valeurs positives
    total_equity: float
    net_debt: float
    market_cap: float
    shares: float
    price: float
    currency: str = ""
    sector: str = ""
    fx_note: str = ""
    website: str = ""
    # Postes supplémentaires (scores de Piotroski et d'Altman), alignés sur `years`.
    revenue: list[float] = field(default_factory=list)
    gross_profit: list[float] = field(default_factory=list)
    operating_cash_flow: list[float] = field(default_factory=list)
    total_assets: list[float] = field(default_factory=list)
    current_assets: list[float] = field(default_factory=list)
    current_liabilities: list[float] = field(default_factory=list)
    long_term_debt: list[float] = field(default_factory=list)
    shares_issued: list[float] = field(default_factory=list)
    retained_earnings: float = math.nan  # dernier bilan
    total_liabilities: float = math.nan  # dernier bilan


@dataclass
class DCFParams:
    discount: float = 0.10
    growth: float = 0.0
    terminal_growth: float = 0.02
    horizon: int = 10
    fcf_years: int = 3


@dataclass
class CheckResult:
    key: str
    name: str
    status: Status
    detail: str
    points: int


@dataclass
class Report:
    ticker: str
    name: str
    currency: str
    tests: list[CheckResult] = field(default_factory=list)
    price: float = math.nan
    price_to_book: float = math.nan
    intrinsic_value: float = math.nan
    margin_of_safety: float = math.nan  # (valeur - cours) / valeur
    valuation_points: int = 0
    score: int = 0
    decision: str = ""  # "ACHETER" | "SURVEILLER" | "ÉVITER" | "NON APPLICABLE"
    verdict: str = ""
    notes: list[str] = field(default_factory=list)
    history: dict[str, list[float]] = field(default_factory=dict)
    years: list[int] = field(default_factory=list)


def _clean(years: list[int], values: list[float]) -> tuple[list[int], list[float]]:
    pairs = [(y, v) for y, v in zip(years, values) if v is not None and not np.isnan(v)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _md(v: float) -> str:
    return f"{v / 1e9:.1f}"


def check_earnings(f: Fundamentals, n_years: int = 4) -> CheckResult:
    yrs, vals = _clean(f.years, f.net_income)
    yrs, vals = yrs[-n_years:], vals[-n_years:]
    if len(vals) < MIN_YEARS:
        return CheckResult("earnings", "Bénéfices", Status.NA, "historique insuffisant", 10)
    bad = [y for y, v in zip(yrs, vals) if v <= 0]
    detail = " → ".join(_md(v) for v in vals) + " Md"
    if bad:
        return CheckResult("earnings", "Bénéfices", Status.FAIL, f"{detail} (perte en {bad})", 0)
    return CheckResult("earnings", "Bénéfices", Status.PASS, detail, 20)


def check_cash(f: Fundamentals, n_years: int = 4) -> CheckResult:
    yrs, vals = _clean(f.years, f.free_cash_flow)
    yrs, vals = yrs[-n_years:], vals[-n_years:]
    if len(vals) < MIN_YEARS:
        return CheckResult("cash", "Cash (FCF)", Status.NA, "historique insuffisant", 10)
    bad = [y for y, v in zip(yrs, vals) if v <= 0]
    detail = " → ".join(_md(v) for v in vals) + " Md"
    if bad:
        return CheckResult("cash", "Cash (FCF)", Status.FAIL, f"{detail} (négatif en {bad})", 0)
    return CheckResult("cash", "Cash (FCF)", Status.PASS, detail, 20)


def check_debt(f: Fundamentals, ok_threshold: float = 3.0) -> CheckResult:
    """ICR = EBIT / intérêts. < 1 : ne paie pas ses intérêts ; 1-3 : fragile."""
    pairs = [
        (e, i)
        for e, i in zip(f.ebit, f.interest_expense)
        if e is not None and i is not None and not np.isnan(e) and not np.isnan(i)
    ]
    if not pairs:
        return CheckResult("debt", "Dette", Status.NA, "EBIT ou intérêts indisponibles", 10)
    e, i = pairs[-1]
    if i == 0:
        return CheckResult("debt", "Dette", Status.PASS, "aucune charge d'intérêts", 20)
    icr = e / i
    detail = f"couverture des intérêts = {icr:.1f}x"
    if icr < 1:
        return CheckResult(
            "debt", "Dette", Status.FAIL, detail + " (<1x : ne paie pas ses intérêts)", 0
        )
    if icr < ok_threshold:
        return CheckResult(
            "debt", "Dette", Status.WARN, detail + f" (<{ok_threshold:.0f}x : fragile)", 10
        )
    return CheckResult("debt", "Dette", Status.PASS, detail, 20)


def intrinsic_value_per_share(f: Fundamentals, p: DCFParams | None = None) -> float:
    """Cash futur actualisé - dette nette, par action.

    FCF de départ = moyenne des `fcf_years` derniers exercices (lisse le cyclique).
    FCF moyen négatif => valeur négative, sans valeur terminale.
    """
    p = p or DCFParams()
    _, fcf = _clean(f.years, f.free_cash_flow)
    if not fcf or f.shares <= 0:
        return math.nan
    base = float(np.mean(fcf[-p.fcf_years :]))
    pv = sum(base * (1 + p.growth) ** t / (1 + p.discount) ** t for t in range(1, p.horizon + 1))
    if base > 0:
        tv = base * (1 + p.growth) ** p.horizon * (1 + p.terminal_growth)
        pv += tv / (p.discount - p.terminal_growth) / (1 + p.discount) ** p.horizon
    return (pv - f.net_debt) / f.shares


def _valuation_points(price: float, value: float) -> int:
    if math.isnan(value) or value <= 0 or price <= 0:
        return 0
    if price <= 0.7 * value:
        return 40
    if price <= value:
        return 25
    if price <= 1.3 * value:
        return 10
    return 0


def analyze(f: Fundamentals, dcf: DCFParams | None = None) -> Report:
    r = Report(f.ticker, f.name, f.currency, price=f.price, years=list(f.years))
    r.history = {
        "Bénéfice net": list(f.net_income),
        "Free cash flow": list(f.free_cash_flow),
    }
    if f.fx_note:
        r.notes.append(f.fx_note)

    if "financial" in f.sector.lower():
        r.decision = "NON APPLICABLE"
        r.verdict = (
            "Banque / assurance : free cash flow et dette n'ont pas le même sens "
            "(la dette est la matière première). La méthode ne s'applique pas."
        )
        return r

    r.tests = [check_earnings(f), check_cash(f), check_debt(f)]
    r.price_to_book = (
        f.market_cap / f.total_equity if f.total_equity and f.total_equity > 0 else math.nan
    )
    r.intrinsic_value = intrinsic_value_per_share(f, dcf)
    if r.intrinsic_value and not math.isnan(r.intrinsic_value) and r.intrinsic_value > 0:
        r.margin_of_safety = (r.intrinsic_value - f.price) / r.intrinsic_value
    r.valuation_points = _valuation_points(f.price, r.intrinsic_value)
    r.score = sum(t.points for t in r.tests) + r.valuation_points

    failed = [t.name for t in r.tests if t.status == Status.FAIL]
    warned = [t.name for t in r.tests if t.status == Status.WARN]
    na = [t.name for t in r.tests if t.status == Status.NA]
    if na:
        r.notes.append(f"Données manquantes pour : {', '.join(na)} (10 pts par défaut).")

    if failed:
        r.decision = "ÉVITER"
        r.verdict = (
            f"Piège : test(s) raté(s) ({', '.join(failed)}). "
            "Le prix ne compte pas tant que ça ne change pas."
        )
    elif math.isnan(r.intrinsic_value) or r.intrinsic_value <= 0:
        r.decision = "ÉVITER"
        r.verdict = "Valeur Buffett nulle ou négative : le cash futur ne couvre pas la dette."
    elif r.score >= 80:
        r.decision = "ACHETER"
        r.verdict = "Entreprise solide à prix décoté : marge de sécurité confortable."
    elif r.score >= 55:
        r.decision = "SURVEILLER"
        if warned:
            r.verdict = (
                f"Entreprise correcte (à surveiller : {', '.join(warned)}), "
                "marge de sécurité limitée."
            )
        else:
            r.verdict = "Entreprise solide mais prix correct ou élevé : peu de marge de sécurité."
    else:
        r.decision = "ÉVITER"
        r.verdict = "Score trop faible : fondamentaux fragiles ou prix trop élevé."
    return r
