"""Données financières d'une entreprise pour la valorisation M&A.

Trois sources possibles :
- société cotée : Yahoo Finance (comptes annuels, cours, bêta, secteur) ;
- n'importe quelle société : saisie dans un tableau ou import Excel/CSV (modèle fourni) ;
- (à venir) société non cotée française : comptes annuels publics de l'INPI.

Les montants sont stockés en unités de la devise (pas en millions) ; les séries sont alignées sur
`years`, de la plus ancienne à la plus récente.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

TEMPLATE_ROWS = {
    "Chiffre d'affaires": "revenue",
    "EBITDA": "ebitda",
    "Dotations aux amortissements": "da",
    "Investissements (capex)": "capex",
    "Variation du BFR": "delta_nwc",
    "Résultat net": "net_income",
}
TEMPLATE_HELP = (
    "Montants en millions, une colonne par année. Capex et variation du BFR en valeurs "
    "positives quand ils consomment du cash."
)


@dataclass
class CompanyFinancials:
    name: str
    currency: str = "EUR"
    ticker: str = ""
    sector: str = ""
    industry: str = ""
    industry_key: str = ""
    listed: bool = False
    years: list[int] = field(default_factory=list)
    revenue: list[float] = field(default_factory=list)
    ebitda: list[float] = field(default_factory=list)
    ebit: list[float] = field(default_factory=list)
    da: list[float] = field(default_factory=list)
    capex: list[float] = field(default_factory=list)  # positif = dépense
    delta_nwc: list[float] = field(
        default_factory=list
    )  # positif = hausse du BFR (consomme du cash)
    net_income: list[float] = field(default_factory=list)
    tax_rate: float = 0.25
    total_debt: float = 0.0
    cash: float = 0.0
    minorities: float = 0.0
    shares: float = math.nan
    price: float = math.nan
    market_cap: float = math.nan
    beta: float = math.nan
    interest_expense: float = math.nan
    high_52w: float = math.nan
    low_52w: float = math.nan
    notes: list[str] = field(default_factory=list)

    @property
    def net_debt(self) -> float:
        return self.total_debt - self.cash

    @property
    def enterprise_value(self) -> float:
        """Valeur d'entreprise de marché (cotées) : capitalisation + dette nette + minoritaires."""
        if math.isnan(self.market_cap):
            return math.nan
        return self.market_cap + self.net_debt + self.minorities

    def last(self, attr: str) -> float:
        vals = [v for v in getattr(self, attr) if v is not None and not math.isnan(v)]
        return vals[-1] if vals else math.nan

    def history_frame(self, scale: float = 1e6) -> pd.DataFrame:
        """Historique lisible (en millions par défaut)."""
        df = pd.DataFrame(
            {
                "Chiffre d'affaires": self.revenue,
                "EBITDA": self.ebitda,
                "EBIT": self.ebit,
                "Dotations aux amortissements": self.da,
                "Capex": self.capex,
                "Variation du BFR": self.delta_nwc,
                "Résultat net": self.net_income,
            },
            index=self.years,
        )
        df = df / scale
        with np.errstate(divide="ignore", invalid="ignore"):
            df["Marge d'EBITDA"] = df["EBITDA"] / df["Chiffre d'affaires"]
        return df.T

    def validate(self) -> CompanyFinancials:
        if not self.years:
            raise ValueError("Aucune année de comptes.")
        n = len(self.years)
        for attr in ("revenue", "ebitda", "da", "capex", "delta_nwc"):
            if len(getattr(self, attr)) != n:
                raise ValueError(f"Série « {attr} » incomplète.")
        if not (self.last("revenue") > 0):
            raise ValueError("Le dernier chiffre d'affaires doit être positif.")
        if math.isnan(self.last("ebitda")):
            raise ValueError("L'EBITDA de la dernière année est manquant.")
        if not 0 <= self.tax_rate <= 0.6:
            raise ValueError("Taux d'impôt hors de la plage acceptée (0 à 60 %).")
        return self


# ----------------------------------------------------------------------------- saisie / Excel


def template_frame() -> pd.DataFrame:
    """Modèle de saisie (exemple d'une PME, en millions)."""
    years = ["2022", "2023", "2024", "2025"]
    data = {
        "Chiffre d'affaires": [42.0, 46.5, 50.8, 54.2],
        "EBITDA": [5.9, 6.7, 7.6, 8.4],
        "Dotations aux amortissements": [1.6, 1.8, 2.0, 2.1],
        "Investissements (capex)": [1.9, 2.2, 2.4, 2.5],
        "Variation du BFR": [0.4, 0.5, 0.4, 0.4],
        "Résultat net": [2.6, 3.0, 3.6, 4.1],
    }
    return pd.DataFrame(data, index=years).T


def read_table_file(content: bytes, filename: str) -> pd.DataFrame:
    """Lit un modèle rempli (Excel ou CSV) : libellés en première colonne, années en colonnes."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(io.BytesIO(content), index_col=0)
        except ImportError as exc:
            raise ValueError(
                "Lecture Excel indisponible sur ce serveur : enregistre le fichier en .csv."
            ) from exc
    elif name.endswith(".csv"):
        text = content.decode("utf-8-sig")
        sep = ";" if text.count(";") > text.count(",") else ","
        df = pd.read_csv(
            io.StringIO(text), sep=sep, index_col=0, decimal="," if sep == ";" else "."
        )
    else:
        raise ValueError("Format non reconnu : utilise un fichier .xlsx ou .csv.")
    df.index = df.index.astype(str).str.strip()
    df.columns = [str(c).strip().split(".")[0] for c in df.columns]
    return df


def from_table(
    table: pd.DataFrame,
    name: str,
    total_debt: float = 0.0,
    cash: float = 0.0,
    minorities: float = 0.0,
    shares: float = math.nan,
    tax_rate: float = 0.25,
    currency: str = "EUR",
    scale: float = 1e6,
) -> CompanyFinancials:
    """Construit les données à partir du tableau (millions par défaut). Bilan en millions aussi."""
    missing = [lbl for lbl in TEMPLATE_ROWS if lbl not in table.index]
    if missing:
        raise ValueError(f"Lignes manquantes dans le tableau : {', '.join(missing)}.")
    cols = [c for c in table.columns if str(c).strip()]
    try:
        years = [int(str(c)[:4]) for c in cols]
    except ValueError as exc:
        raise ValueError("Les colonnes doivent être des années (ex. 2024).") from exc
    order = np.argsort(years)
    years = [years[i] for i in order]
    cols = [cols[i] for i in order]

    def row(label: str) -> list[float]:
        vals = pd.to_numeric(table.loc[label, cols], errors="coerce").astype(float)
        return [float(v) * scale for v in vals]

    values = {attr: row(lbl) for lbl, attr in TEMPLATE_ROWS.items()}
    ebit = [e - d for e, d in zip(values["ebitda"], values["da"])]
    return CompanyFinancials(
        name=name or "Entreprise",
        currency=currency,
        years=years,
        ebit=ebit,
        tax_rate=tax_rate,
        total_debt=total_debt * scale,
        cash=cash * scale,
        minorities=minorities * scale,
        shares=shares,
        listed=False,
        **values,
    ).validate()


# ----------------------------------------------------------------------------- Yahoo Finance


def _row(df: pd.DataFrame | None, names: list[str]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for n in names:
        if n in df.index:
            s = df.loc[n].dropna()
            if not s.empty:
                return s.sort_index()
    return None


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def from_yahoo(ticker: str, ticker_factory: Callable | None = None) -> CompanyFinancials:
    if ticker_factory is None:
        import yfinance as yf

        ticker_factory = yf.Ticker
    t = ticker_factory(ticker)
    try:
        info = t.info or {}
        inc, cf, bs = t.income_stmt, t.cashflow, t.balance_sheet
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{ticker} : Yahoo Finance injoignable ({exc})") from exc

    rev = _row(inc, ["Total Revenue", "Operating Revenue"])
    if rev is None:
        raise ValueError(f"{ticker} : comptes indisponibles (ticker invalide ?)")
    idx = rev.index

    def align(s: pd.Series | None, sign: float = 1.0) -> list[float]:
        if s is None:
            return [math.nan] * len(idx)
        return [sign * _num(s.get(d, np.nan)) for d in idx]

    ebit = align(_row(inc, ["EBIT", "Operating Income"]))
    da_row = _row(cf, ["Depreciation And Amortization", "Depreciation Amortization Depletion"])
    if da_row is None:
        da_row = _row(inc, ["Reconciled Depreciation"])
    da = align(da_row)
    ebitda = align(_row(inc, ["EBITDA", "Normalized EBITDA"]))
    ebitda = [
        e if not math.isnan(e) else (b + d if not (math.isnan(b) or math.isnan(d)) else math.nan)
        for e, b, d in zip(ebitda, ebit, da)
    ]
    da = [d if not math.isnan(d) else e - b for d, e, b in zip(da, ebitda, ebit)]
    capex = [
        abs(x) if not math.isnan(x) else math.nan for x in align(_row(cf, ["Capital Expenditure"]))
    ]
    dnwc = align(_row(cf, ["Change In Working Capital"]), sign=-1.0)

    tax = _row(inc, ["Tax Rate For Calcs"])
    tax_rate = _num(tax.iloc[-1]) if tax is not None else math.nan
    if math.isnan(tax_rate):
        prov, pre = _row(inc, ["Tax Provision"]), _row(inc, ["Pretax Income"])
        if prov is not None and pre is not None and _num(pre.iloc[-1]) > 0:
            tax_rate = _num(prov.iloc[-1]) / _num(pre.iloc[-1])
    tax_rate = 0.25 if math.isnan(tax_rate) else min(max(tax_rate, 0.0), 0.45)

    last = bs.columns.max() if bs is not None and not bs.empty else None

    def bs_val(names: list[str]) -> float:
        if last is None:
            return math.nan
        for n in names:
            if n in bs.index and not pd.isna(bs.loc[n, last]):
                return _num(bs.loc[n, last])
        return math.nan

    debt = bs_val(["Total Debt"])
    cash = bs_val(["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
    minority = bs_val(["Minority Interest"])
    interest = _row(inc, ["Interest Expense", "Interest Expense Non Operating"])

    price = _num(info.get("currentPrice") or info.get("regularMarketPrice"))
    shares = _num(info.get("sharesOutstanding"))
    mcap = _num(info.get("marketCap"))
    hi, lo = _num(info.get("fiftyTwoWeekHigh")), _num(info.get("fiftyTwoWeekLow"))
    notes = []
    fin_ccy, px_ccy = info.get("financialCurrency") or "", info.get("currency") or ""
    if fin_ccy and px_ccy and fin_ccy != px_ccy:
        from quantlab.buffett.provider import _fx_rate

        rate = _fx_rate(px_ccy, fin_ccy, ticker_factory)
        if math.isnan(rate):
            notes.append(f"Cours en {px_ccy}, comptes en {fin_ccy} : conversion indisponible.")
        else:
            price, mcap, hi, lo = price * rate, mcap * rate, hi * rate, lo * rate
            notes.append(f"Cours converti de {px_ccy} en {fin_ccy} (taux {rate:.4f}).")

    return CompanyFinancials(
        name=info.get("longName") or info.get("shortName") or ticker,
        currency=fin_ccy or px_ccy or "EUR",
        ticker=ticker.upper(),
        sector=info.get("sector", "") or "",
        industry=info.get("industry", "") or "",
        industry_key=info.get("industryKey", "") or "",
        listed=True,
        years=[d.year for d in idx],
        revenue=align(rev),
        ebitda=ebitda,
        ebit=ebit,
        da=da,
        capex=capex,
        delta_nwc=[0.0 if math.isnan(x) else x for x in dnwc],
        net_income=align(_row(inc, ["Net Income", "Net Income Common Stockholders"])),
        tax_rate=tax_rate,
        total_debt=0.0 if math.isnan(debt) else debt,
        cash=0.0 if math.isnan(cash) else cash,
        minorities=0.0 if math.isnan(minority) else minority,
        shares=shares,
        price=price,
        market_cap=mcap,
        beta=_num(info.get("beta")),
        interest_expense=abs(_num(interest.iloc[-1])) if interest is not None else math.nan,
        high_52w=hi,
        low_52w=lo,
        notes=notes,
    )
