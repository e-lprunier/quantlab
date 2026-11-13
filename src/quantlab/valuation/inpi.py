"""Sociétés non cotées françaises : recherche (API Recherche d'entreprises) et comptes annuels
publics (API Entreprises de l'INPI, registre national des entreprises).

- Recherche par nom ou SIREN : https://recherche-entreprises.api.gouv.fr/search (sans compte).
- Comptes : https://registre-national-entreprises.inpi.fr/api (compte data.inpi.fr requis ;
  identifiants dans les secrets Streamlit, section [inpi]).

Les « bilans saisis » donnent la liasse fiscale sous forme de codes (FJ = chiffre d'affaires,
GG = résultat d'exploitation…). Le capex et la variation du BFR n'y figurent pas directement :
le capex est approché par les amortissements et le BFR mis à 0, à ajuster dans l'onglet.
Les petites sociétés peuvent rendre leur compte de résultat confidentiel.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

SEARCH_URL = "https://recherche-entreprises.api.gouv.fr/search"
INPI_BASE = "https://registre-national-entreprises.inpi.fr/api"


class INPIError(RuntimeError):
    """Erreur d'accès ou de lecture des données INPI (message lisible pour l'utilisateur)."""


# ----------------------------------------------------------------------------- recherche


@dataclass(frozen=True)
class CompanyHit:
    siren: str
    name: str
    city: str
    naf: str
    headcount: str
    active: bool
    revenue: float  # dernier chiffre d'affaires connu (peut manquer)
    revenue_year: str


def _http_json(
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    method: str = "GET",
    json: dict | None = None,
    timeout: int = 20,
) -> Any:
    import requests

    r = requests.request(method, url, params=params, headers=headers, json=json, timeout=timeout)
    if r.status_code == 401:
        raise INPIError("Identifiants INPI refusés : vérifie l'e-mail et le mot de passe.")
    if r.status_code == 403:
        raise INPIError(
            "Accès refusé : vérifie que l'accès « APIs RNE » est actif sur data.inpi.fr."
        )
    if r.status_code == 404:
        raise INPIError("Société ou document introuvable.")
    if r.status_code == 429:
        raise INPIError("Quota journalier de l'API atteint : réessaie demain.")
    r.raise_for_status()
    return r.json()


def search_companies_fr(
    query: str, per_page: int = 10, get_json: Callable[..., Any] | None = None
) -> list[CompanyHit]:
    """Sociétés françaises par nom ou SIREN (API publique, sans compte)."""
    query = query.strip()
    if not query:
        return []
    get_json = get_json or _http_json
    try:
        data = get_json(SEARCH_URL, params={"q": query, "per_page": per_page, "page": 1})
    except INPIError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise INPIError(f"Recherche indisponible : {exc}") from exc
    hits = []
    for r in data.get("results", []) or []:
        fin = r.get("finances") or {}
        year = max(fin) if fin else ""
        ca = (fin.get(year) or {}).get("ca") if year else None
        siege = r.get("siege") or {}
        hits.append(
            CompanyHit(
                siren=str(r.get("siren", "")),
                name=r.get("nom_complet") or r.get("nom_raison_sociale") or "",
                city=siege.get("libelle_commune") or "",
                naf=r.get("activite_principale") or "",
                headcount=str(r.get("tranche_effectif_salarie") or ""),
                active=(r.get("etat_administratif") or "A") == "A",
                revenue=float(ca) if ca not in (None, "") else math.nan,
                revenue_year=str(year),
            )
        )
    return hits


# ----------------------------------------------------------------------------- liasses fiscales

# Comptes complets (typeBilan C) : code -> (page, colonne N, colonne N-1)
CODES_C = {
    "revenue": [("FJ", "m3", "m4")],
    "ebit": [("GG", "m3", "m4")],
    "da": [("GA", "m3", "m4")],
    "net_income": [("HN", "m1", "m2")],
    "equity": [("DL", "m1", "m2")],
    "debt": [("DS", "m1", "m2"), ("DT", "m1", "m2"), ("DU", "m1", "m2"), ("DV", "m1", "m2")],
    "cash": [("CF", "m3", "m4"), ("CD", "m3", "m4")],
    "total_assets": [("CO", "m3", "m4")],
}
# Comptes simplifiés (typeBilan S, liasse 2033) : le chiffre d'affaires est la somme des lignes.
CODES_S = {
    "revenue": [
        ("209", "m1", "m2"),
        ("210", "m1", "m2"),
        ("214", "m1", "m2"),
        ("215", "m1", "m2"),
        ("217", "m1", "m2"),
        ("218", "m1", "m2"),
    ],
    "ebit": [("270", "m1", "m2")],
    "da": [("254", "m1", "m2")],
    "net_income": [("310", "m1", "m2")],
    "equity": [("142", "m3", "m4")],
    "debt": [("156", "m3", "m4")],
    "cash": [("084", "m3", "m4")],
    "total_assets": [("110", "m3", "m4")],
}
CURRENT_ONLY = {"equity", "debt", "cash", "total_assets"}  # postes de bilan : année N seulement


def _to_float(v) -> float:
    if v is None or v == "":
        return math.nan
    try:
        return float(str(v).replace(" ", "").replace(",", "."))
    except ValueError:
        return math.nan


def _liasses(doc: dict) -> dict[str, dict]:
    bilan = (doc.get("bilanSaisi") or {}).get("bilan") or {}
    pages = ((bilan.get("detail") or {}).get("pages")) or []
    out = {}
    for page in pages:
        for li in page.get("liasses") or []:
            code = str(li.get("code", "")).strip().upper()
            if code:
                out[code] = li
    return out


def _closing_year(doc: dict) -> int | None:
    for src in (doc, ((doc.get("bilanSaisi") or {}).get("bilan") or {}).get("identite") or {}):
        d = src.get("dateCloture") or src.get("dateClotureExercice")
        if d:
            m = re.search(r"(\d{4})", str(d))
            if m:
                return int(m.group(1))
    return None


@dataclass
class ParsedAccounts:
    year: int
    kind: str  # "C" complet, "S" simplifié, autre
    values: dict[str, float] = field(default_factory=dict)
    previous: dict[str, float] = field(default_factory=dict)  # colonne N-1


def parse_bilan_saisi(doc: dict) -> ParsedAccounts:
    """Extrait les postes utiles d'un bilan saisi (JSON de l'API INPI)."""
    year = _closing_year(doc)
    if year is None:
        raise INPIError("Bilan sans date de clôture.")
    kind = str(doc.get("typeBilan") or "C").upper()
    codes = CODES_S if kind == "S" else CODES_C
    lis = _liasses(doc)
    cur, prev = {}, {}
    for key, specs in codes.items():
        vals_n, vals_p, found = [], [], False
        for code, col_n, col_p in specs:
            li = lis.get(code)
            if li is None:
                continue
            found = True
            n = _to_float(li.get(col_n))
            if math.isnan(n) and col_n == "m3":
                n = _to_float(li.get("m1"))  # repli si la colonne attendue est vide
            vals_n.append(n)
            vals_p.append(_to_float(li.get(col_p)))
        if found:
            cur[key] = (
                sum(v for v in vals_n if not math.isnan(v))
                if any(not math.isnan(v) for v in vals_n)
                else math.nan
            )
            if key not in CURRENT_ONLY:
                prev[key] = (
                    sum(v for v in vals_p if not math.isnan(v))
                    if any(not math.isnan(v) for v in vals_p)
                    else math.nan
                )
    return ParsedAccounts(year, kind, cur, prev)


def accounts_table(
    parsed: list[ParsedAccounts],
) -> tuple[pd.DataFrame, dict[str, float], list[str]]:
    """Tableau au format du modèle de saisie (en millions) + postes de bilan du dernier exercice.

    Pour chaque année, on privilégie le bilan de l'année ; à défaut, la colonne N-1 du suivant.
    """
    if not parsed:
        raise INPIError("Aucun bilan exploitable.")
    by_year: dict[int, dict[str, float]] = {}
    for p in sorted(parsed, key=lambda x: x.year):
        prev_year = p.year - 1
        if p.previous and prev_year not in by_year:
            by_year[prev_year] = dict(p.previous)
        by_year[p.year] = {**by_year.get(p.year, {}), **p.values}
    years = sorted(y for y, v in by_year.items() if not math.isnan(v.get("revenue", math.nan)))
    notes = []
    if not years:
        raise INPIError(
            "Chiffre d'affaires non publié : la société a sans doute rendu son compte de résultat "
            "confidentiel. Saisis ses comptes à la main si tu les as."
        )
    years = years[-5:]

    def col(y: int, key: str) -> float:
        return by_year[y].get(key, math.nan) / 1e6

    rows = {
        "Chiffre d'affaires": [col(y, "revenue") for y in years],
        "EBITDA": [
            col(y, "ebit") + (0 if math.isnan(col(y, "da")) else col(y, "da")) for y in years
        ],
        "Dotations aux amortissements": [col(y, "da") for y in years],
        "Investissements (capex)": [col(y, "da") for y in years],
        "Variation du BFR": [0.0 for _ in years],
        "Résultat net": [col(y, "net_income") for y in years],
    }
    table = pd.DataFrame(rows, index=[str(y) for y in years]).T
    last = by_year[years[-1]]
    balance = {
        "debt": last.get("debt", math.nan) / 1e6,
        "cash": last.get("cash", math.nan) / 1e6,
        "equity": last.get("equity", math.nan) / 1e6,
    }
    notes.append(
        "Capex supposé égal aux amortissements et variation du BFR mise à 0 (non publiés dans la "
        "liasse) : ajuste-les si tu connais les vrais chiffres."
    )
    if any(p.kind == "S" for p in parsed):
        notes.append(
            "Comptes simplifiés : EBITDA approché par résultat d'exploitation + dotations."
        )
    return table, balance, notes


# ----------------------------------------------------------------------------- client INPI


def _is_confidential(b: dict) -> bool:
    c = str(b.get("confidentiality") or "").lower()
    return "confidentiel" in c and "non" not in c


def describe_filings(siren: str, pdfs: list[dict], saisis: list[dict]) -> str:
    """Résumé des comptes déposés au greffe, pour expliquer ce qui est disponible."""
    link = f"Fiche : https://data.inpi.fr/entreprises/{siren}"
    if not pdfs and not saisis:
        return f"Aucun compte annuel déposé au registre pour ce SIREN. {link}"
    years = sorted({str(b.get("dateCloture") or "")[:4] for b in pdfs + saisis} - {""})
    conf = sum(_is_confidential(b) for b in pdfs)
    parts = [f"{len(pdfs)} dépôt(s) de comptes"]
    if years:
        parts.append(
            f"exercices {years[0]} à {years[-1]}" if len(years) > 1 else f"exercice {years[0]}"
        )
    if conf:
        parts.append(f"dont {conf} confidentiel(s)")
    parts.append(f"{len(saisis)} disponible(s) en données chiffrées")
    hint = ""
    if pdfs and not saisis:
        hint = (
            " Les comptes n'existent qu'en PDF (ou sont confidentiels) : saisis les chiffres "
            "à la main depuis la fiche."
        )
    elif conf and conf >= len(pdfs):
        hint = " La société a choisi la confidentialité de ses comptes."
    return f"{', '.join(parts)}.{hint} {link}"


class INPIClient:
    def __init__(
        self,
        username: str,
        password: str,
        base: str = INPI_BASE,
        http: Callable[..., Any] | None = None,
    ):
        if not username or not password:
            raise INPIError("Identifiants INPI manquants (secrets Streamlit, section [inpi]).")
        self.username, self.password, self.base = username, password, base.rstrip("/")
        self.http = http or _http_json
        self.token: str | None = None

    def login(self) -> str:
        data = self.http(
            f"{self.base}/sso/login",
            method="POST",
            json={"username": self.username, "password": self.password},
        )
        token = (data or {}).get("token")
        if not token:
            raise INPIError("Connexion INPI impossible : pas de jeton renvoyé.")
        self.token = token
        return token

    def get(self, path: str, params: dict | None = None) -> Any:
        if self.token is None:
            self.login()
        return self.http(
            f"{self.base}{path}", params=params, headers={"Authorization": f"Bearer {self.token}"}
        )

    def bilans_saisis(self, siren: str, limit: int = 6) -> tuple[list[dict], str]:
        """Bilans saisis exploitables (les plus récents) et un diagnostic lisible des dépôts."""
        siren = re.sub(r"\D", "", siren)
        if len(siren) != 9:
            raise INPIError("Le SIREN doit compter 9 chiffres.")
        att = self.get(f"/companies/{siren}/attachments") or {}
        pdfs = [b for b in att.get("bilans") or [] if not b.get("deleted")]
        saisis = [b for b in att.get("bilansSaisis") or [] if not b.get("deleted")]
        saisis.sort(key=lambda b: str(b.get("dateCloture") or ""), reverse=True)
        docs = []
        for b in saisis[:limit]:
            try:
                doc = (
                    b
                    if (b.get("bilanSaisi") or {}).get("bilan")
                    else self.get(f"/bilans-saisis/{b['id']}")
                )
            except INPIError:
                continue
            docs.append(doc)
        return docs, describe_filings(siren, pdfs, saisis)

    def accounts(self, siren: str) -> tuple[pd.DataFrame, dict[str, float], list[str]]:
        docs, diag = self.bilans_saisis(siren)
        parsed = []
        for d in docs:
            try:
                parsed.append(parse_bilan_saisi(d))
            except INPIError:
                continue
        if not parsed:
            raise INPIError(f"Pas de comptes chiffrés exploitables. {diag}")
        try:
            table, bal, notes = accounts_table(parsed)
        except INPIError as exc:
            raise INPIError(f"{exc} {diag}") from exc
        return table, bal, notes + [diag]
