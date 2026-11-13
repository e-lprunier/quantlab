"""Scores de santé financière : Piotroski (F-score) et Altman (Z-score).

Piotroski (2000) : 9 critères binaires, sur les deux derniers exercices.
  Rentabilité : ROA > 0, cash d'exploitation > 0, ROA en hausse, cash d'exploitation > bénéfice.
  Structure   : dette long terme / actif en baisse, liquidité courante en hausse, pas de dilution.
  Efficacité  : marge brute en hausse, rotation de l'actif en hausse.
  8-9 excellente, 6-7 bonne, 4-5 moyenne, 0-3 faible. Les critères sans données sont ignorés et
  le score est ramené sur 9 (si au moins 6 critères sont calculables).

Altman (1968) : Z = 1,2 X1 + 1,4 X2 + 3,3 X3 + 0,6 X4 + 1,0 X5
  X1 fonds de roulement / actif, X2 bénéfices accumulés / actif, X3 EBIT / actif,
  X4 capitalisation / dettes totales, X5 chiffre d'affaires / actif.
  > 2,99 zone sûre, 1,81-2,99 zone grise, < 1,81 zone de détresse (risque de faillite).
  Conçu pour les entreprises industrielles : souvent bas pour les services aux collectivités,
  BTP, télécoms ou distributeurs (beaucoup d'actifs et de dettes) sans que ce soit alarmant, et
  Yahoo Finance ne fournit pas toujours les bénéfices accumulés des sociétés européennes.
  Il est donc affiché à titre indicatif : il ne compte pas dans le score qualité et n'alerte que
  s'il confirme un Piotroski faible (voir `QualityReport.altman_alert`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from quantlab.buffett import Fundamentals

ALTMAN_SAFE, ALTMAN_DISTRESS = 2.99, 1.81
ALTMAN_ALERT_MAX_PIOTROSKI = 4  # Altman n'alerte que si Piotroski <= 4/9


def _ok(*xs: float) -> bool:
    return all(x is not None and not math.isnan(x) for x in xs)


def _last_two(values: list[float]) -> tuple[float, float]:
    """(année N, année N-1) sur les deux dernières positions, NaN si absent."""
    if len(values) < 2:
        return (values[-1] if values else math.nan), math.nan
    return values[-1], values[-2]


def _div(a: float, b: float) -> float:
    return a / b if _ok(a, b) and b != 0 else math.nan


@dataclass
class Criterion:
    group: str
    name: str
    passed: bool | None  # None = données manquantes
    detail: str


@dataclass
class PiotroskiResult:
    points: int
    available: int
    criteria: list[Criterion] = field(default_factory=list)

    @property
    def score(self) -> int | None:
        """Score ramené sur 9 (None si moins de 6 critères calculables)."""
        if self.available < 6:
            return None
        return round(self.points / self.available * 9)

    @property
    def label(self) -> str:
        s = self.score
        if s is None:
            return "Données insuffisantes"
        return "Excellente" if s >= 8 else "Bonne" if s >= 6 else "Moyenne" if s >= 4 else "Faible"


@dataclass
class AltmanResult:
    z: float
    zone: str  # "Sûre" | "Grise" | "Détresse" | "n/d"
    components: dict[str, float] = field(default_factory=dict)
    partial: bool = False  # un poste manquait (compté à 0)


@dataclass
class QualityReport:
    piotroski: PiotroskiResult
    altman: AltmanResult

    @property
    def score(self) -> float:
        """Score qualité /100 = Piotroski ramené sur 100 (50 si données insuffisantes)."""
        p = self.piotroski.score
        return 50.0 if p is None else p / 9 * 100

    @property
    def altman_alert(self) -> bool:
        """Zone de détresse d'Altman confirmée par un Piotroski faible."""
        p = self.piotroski.score
        return self.altman.zone == "Détresse" and p is not None and p <= ALTMAN_ALERT_MAX_PIOTROSKI


def piotroski(f: Fundamentals) -> PiotroskiResult:
    ni, ni0 = _last_two(f.net_income)
    ta, ta0 = _last_two(f.total_assets)
    cfo, _ = _last_two(f.operating_cash_flow)
    ltd, ltd0 = _last_two(f.long_term_debt)
    ca, ca0 = _last_two(f.current_assets)
    cl, cl0 = _last_two(f.current_liabilities)
    sh, sh0 = _last_two(f.shares_issued)
    rev, rev0 = _last_two(f.revenue)
    gp, gp0 = _last_two(f.gross_profit)

    roa, roa0 = _div(ni, ta), _div(ni0, ta0)
    lev, lev0 = _div(ltd, ta), _div(ltd0, ta0)
    cr, cr0 = _div(ca, cl), _div(ca0, cl0)
    gm, gm0 = _div(gp, rev), _div(gp0, rev0)
    at, at0 = _div(rev, ta), _div(rev0, ta0)

    def crit(group, name, cond_ok, passed, detail):
        return Criterion(
            group, name, bool(passed) if cond_ok else None, detail if cond_ok else "n/d"
        )

    c = [
        crit(
            "Rentabilité",
            "Rentabilité de l'actif positive",
            _ok(roa),
            roa > 0 if _ok(roa) else 0,
            f"ROA {roa:.1%}" if _ok(roa) else "",
        ),
        crit(
            "Rentabilité",
            "Cash d'exploitation positif",
            _ok(cfo),
            cfo > 0 if _ok(cfo) else 0,
            f"{cfo / 1e9:.1f} Md" if _ok(cfo) else "",
        ),
        crit(
            "Rentabilité",
            "Rentabilité de l'actif en hausse",
            _ok(roa, roa0),
            _ok(roa, roa0) and roa > roa0,
            f"{roa0:.1%} → {roa:.1%}" if _ok(roa, roa0) else "",
        ),
        crit(
            "Rentabilité",
            "Cash d'exploitation supérieur au bénéfice",
            _ok(cfo, ni),
            _ok(cfo, ni) and cfo > ni,
            f"{cfo / 1e9:.1f} vs {ni / 1e9:.1f} Md" if _ok(cfo, ni) else "",
        ),
        crit(
            "Structure",
            "Endettement long terme en baisse",
            _ok(lev, lev0),
            _ok(lev, lev0) and (lev < lev0 or (lev == 0 and lev0 == 0)),
            f"{lev0:.1%} → {lev:.1%} de l'actif" if _ok(lev, lev0) else "",
        ),
        crit(
            "Structure",
            "Liquidité courante en hausse",
            _ok(cr, cr0),
            _ok(cr, cr0) and cr > cr0,
            f"{cr0:.2f} → {cr:.2f}" if _ok(cr, cr0) else "",
        ),
        crit(
            "Structure",
            "Pas de nouvelles actions émises",
            _ok(sh, sh0),
            _ok(sh, sh0) and sh <= sh0 * 1.001,
            f"{sh0 / 1e6:,.0f} → {sh / 1e6:,.0f} M d'actions" if _ok(sh, sh0) else "",
        ),
        crit(
            "Efficacité",
            "Marge brute en hausse",
            _ok(gm, gm0),
            _ok(gm, gm0) and gm > gm0,
            f"{gm0:.1%} → {gm:.1%}" if _ok(gm, gm0) else "",
        ),
        crit(
            "Efficacité",
            "Rotation de l'actif en hausse",
            _ok(at, at0),
            _ok(at, at0) and at > at0,
            f"{at0:.2f} → {at:.2f}" if _ok(at, at0) else "",
        ),
    ]
    known = [x for x in c if x.passed is not None]
    return PiotroskiResult(sum(x.passed for x in known), len(known), c)


def altman(f: Fundamentals) -> AltmanResult:
    ta, _ = _last_two(f.total_assets)
    if not _ok(ta) or ta <= 0:
        return AltmanResult(math.nan, "n/d")
    ca, _ = _last_two(f.current_assets)
    cl, _ = _last_two(f.current_liabilities)
    ebit, _ = _last_two(f.ebit)
    rev, _ = _last_two(f.revenue)
    tl = f.total_liabilities
    if not _ok(tl) and _ok(f.total_equity):
        tl = ta - f.total_equity
    if not _ok(ebit, rev, tl, f.market_cap) or tl <= 0:
        return AltmanResult(math.nan, "n/d")

    partial = False
    x1 = _div(ca - cl, ta) if _ok(ca, cl) else math.nan
    x2 = _div(f.retained_earnings, ta)
    if math.isnan(x1):
        x1, partial = 0.0, True
    if math.isnan(x2):
        x2, partial = 0.0, True
    comps = {
        "Fonds de roulement / actif": x1,
        "Bénéfices accumulés / actif": x2,
        "EBIT / actif": ebit / ta,
        "Capitalisation / dettes": f.market_cap / tl,
        "Chiffre d'affaires / actif": rev / ta,
    }
    w = [1.2, 1.4, 3.3, 0.6, 1.0]
    z = sum(wi * v for wi, v in zip(w, comps.values()))
    zone = "Sûre" if z > ALTMAN_SAFE else "Grise" if z >= ALTMAN_DISTRESS else "Détresse"
    return AltmanResult(z, zone, comps, partial)


def quality_report(f: Fundamentals) -> QualityReport:
    return QualityReport(piotroski(f), altman(f))
