"""BODACC : annonces légales françaises (open data, sans compte ni clé).

Le BODACC ne contient aucun chiffre comptable : ce sont des annonces publiées au Bulletin
officiel des annonces civiles et commerciales. Il complète l'INPI sur trois points :

1. **Procédures collectives** : sauvegarde, redressement, liquidation, plan de cession.
   Un DCF sur une société en redressement n'a pas de sens : l'onglet M&A l'affiche en alerte.
2. **Dépôts de comptes** : dit si les comptes ont été déposés et s'ils sont accompagnés d'une
   déclaration de confidentialité. Explique pourquoi l'INPI ne renvoie parfois aucun chiffre.
3. **Ventes et cessions** : cessions de fonds de commerce avec leur prix. Ce sont de vraies
   transactions françaises, mais l'annonce ne publie ni le chiffre d'affaires ni l'EBITDA de la
   cible : on en tire une fourchette de **prix**, pas des multiples.

API : https://bodacc-datadila.opendatasoft.com (Opendatasoft Explore v2.1), jeu de données
`annonces-commerciales`.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable

BASE = "https://bodacc-datadila.opendatasoft.com/api/explore/v2.1"
DATASET = "annonces-commerciales"
MAX_LIMIT = 100  # plafond de l'API par requête


class BodaccError(RuntimeError):
    """Erreur d'accès au BODACC, avec un message lisible."""


# ----------------------------------------------------------------------------- HTTP


def _http_json(url: str, params: dict | None = None, timeout: int = 20) -> Any:
    import requests

    r = requests.get(url, params=params, timeout=timeout, headers={"Accept": "application/json"})
    if r.status_code == 429:
        raise BodaccError("Trop de requêtes au BODACC : réessaie dans un instant.")
    if r.status_code >= 500:
        raise BodaccError("Le service BODACC est momentanément indisponible.")
    if r.status_code >= 400:
        raise BodaccError(f"Requête BODACC refusée ({r.status_code}).")
    return r.json()


def fetch_records(
    where: str,
    limit: int = 50,
    order_by: str = "dateparution DESC",
    get_json: Callable[..., Any] | None = None,
) -> list[dict]:
    """Annonces correspondant au filtre ODSQL `where`."""
    get_json = get_json or _http_json
    params = {"where": where, "limit": min(max(limit, 1), MAX_LIMIT), "order_by": order_by}
    try:
        data = get_json(f"{BASE}/catalog/datasets/{DATASET}/records", params=params)
    except BodaccError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise BodaccError(f"BODACC injoignable : {exc}") from exc
    return list((data or {}).get("results") or [])


def _clean_siren(siren: str) -> str:
    digits = re.sub(r"\D", "", siren or "")
    if len(digits) != 9:
        raise BodaccError("Le SIREN doit compter 9 chiffres.")
    return digits


def _siren_filters(siren: str) -> list[str]:
    """Plusieurs écritures possibles du SIREN dans le champ `registre` du BODACC."""
    d = _clean_siren(siren)
    spaced = f"{d[:3]} {d[3:6]} {d[6:]}"
    return [f'registre like "{d}"', f'registre like "{spaced}"', f'search(registre, "{d}")']


def company_records(
    siren: str, limit: int = 100, get_json: Callable[..., Any] | None = None
) -> list[dict]:
    """Toutes les annonces d'une société. Essaie plusieurs écritures du SIREN."""
    last: BodaccError | None = None
    for where in _siren_filters(siren):
        try:
            rows = fetch_records(where, limit=limit, get_json=get_json)
        except BodaccError as exc:
            last = exc
            continue
        if rows:
            return rows
    if last is not None:
        raise last
    return []


# ----------------------------------------------------------------------------- lecture


def _as_obj(value: Any) -> Any:
    """Les champs imbriqués du BODACC arrivent tantôt en JSON, tantôt déjà décodés."""
    if value is None or isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except ValueError:
            return text
    return value


def _first_dict(value: Any) -> dict:
    obj = _as_obj(value)
    if isinstance(obj, list):
        obj = next((x for x in obj if isinstance(x, dict)), None)
    return obj if isinstance(obj, dict) else {}


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", str(text or "").lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _raw_text(record: dict) -> str:
    """Tout le texte d'une annonce, pour chercher un mot-clé sans dépendre d'un champ précis."""
    parts = []
    for v in record.values():
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, (dict, list)):
            parts.append(json.dumps(v, ensure_ascii=False))
    return " ".join(parts)


def _company_name(record: dict) -> str:
    name = (record.get("commercant") or "").strip()
    if name:
        return name
    personne = _first_dict(record.get("listepersonnes"))
    for key in ("personneMorale", "personnePhysique"):
        block = _first_dict(personne.get(key)) if personne else {}
        for f in ("denomination", "nom", "nomUsage"):
            if block.get(f):
                return str(block[f]).strip()
    return ""


def _date_of(record: dict) -> str:
    for f in ("dateparution", "dateParution"):
        if record.get(f):
            return str(record[f])[:10]
    return ""


# ----------------------------------------------------------------------------- 1. procédures


OPENING = ("ouverture", "ouvre")
CLOSING = ("cloture", "clôture", "fin de la procedure")
LIQUIDATION = ("liquidation",)
PLAN = ("plan de redressement", "plan de cession", "plan de sauvegarde", "arretant le plan")


@dataclass(frozen=True)
class Judgment:
    date: str
    nature: str
    tribunal: str
    detail: str

    @property
    def kind(self) -> str:
        n = _norm(f"{self.nature} {self.detail}")
        if any(k in n for k in CLOSING):
            return "clôture"
        if any(k in n for k in LIQUIDATION):
            return "liquidation"
        if any(k in n for k in PLAN):
            return "plan"
        if any(k in n for k in OPENING):
            return "ouverture"
        return "autre"


@dataclass(frozen=True)
class CollectiveStatus:
    judgments: list[Judgment] = field(default_factory=list)
    checked: bool = True

    @property
    def latest(self) -> Judgment | None:
        return self.judgments[0] if self.judgments else None

    @property
    def alert(self) -> bool:
        """Procédure vraisemblablement en cours : dernier jugement autre qu'une clôture."""
        last = self.latest
        return bool(last) and last.kind != "clôture"

    @property
    def severe(self) -> bool:
        return bool(self.latest) and self.latest.kind == "liquidation"

    @property
    def headline(self) -> str:
        last = self.latest
        if last is None:
            return "Aucune procédure collective publiée au BODACC."
        when = f" le {_fr_date(last.date)}" if last.date else ""
        if not self.alert:
            return f"Procédure collective clôturée{when}."
        return f"{last.nature or 'Procédure collective'}{when}."


def _fr_date(iso: str) -> str:
    try:
        y, m, d = str(iso)[:10].split("-")
        return f"{d}/{m}/{y}"
    except ValueError:
        return str(iso)


def parse_judgment(record: dict) -> Judgment | None:
    j = _first_dict(record.get("jugement"))
    text = _raw_text(record)
    nature = str(j.get("nature") or j.get("famille") or "").strip()
    detail = str(j.get("complementJugement") or j.get("complement") or "").strip()
    if not nature and not detail:
        n = _norm(text)
        if not any(
            k in n for k in ("procedure collective", "redressement", "liquidation", "sauvegarde")
        ):
            return None
        nature = "Procédure collective"
    return Judgment(
        date=str(j.get("date") or "")[:10] or _date_of(record),
        nature=nature,
        tribunal=str(record.get("tribunal") or "").strip(),
        detail=detail,
    )


def collective_status(records: list[dict]) -> CollectiveStatus:
    out = []
    for r in records:
        fam = _norm(r.get("familleavis_lib") or r.get("familleavis") or "")
        has_judgment = bool(_first_dict(r.get("jugement")))
        if "collective" not in fam and "retablissement" not in fam and not has_judgment:
            continue
        j = parse_judgment(r)
        if j is not None:
            out.append(j)
    out.sort(key=lambda x: x.date or "", reverse=True)
    return CollectiveStatus(out)


# ----------------------------------------------------------------------------- 2. comptes


CONFIDENTIAL_HINTS = ("confidentialite", "l. 232-25", "l.232-25", "article l 232-25")


@dataclass(frozen=True)
class AccountsFiling:
    closing_date: str  # exercice clos le
    published: str  # date de parution de l'annonce
    confidential: bool
    kind: str = ""

    @property
    def year(self) -> str:
        return self.closing_date[:4] if self.closing_date else ""


def parse_filing(record: dict) -> AccountsFiling | None:
    d = _first_dict(record.get("depot"))
    text = _norm(_raw_text(record))
    closing = str(d.get("dateCloture") or d.get("dateCloture1") or "")[:10]
    if not d and "comptes annuels" not in text:
        return None
    return AccountsFiling(
        closing_date=closing,
        published=_date_of(record),
        confidential=any(h in text for h in CONFIDENTIAL_HINTS),
        kind=str(d.get("typeDepot") or "").strip(),
    )


def accounts_filings(records: list[dict]) -> list[AccountsFiling]:
    out = []
    for r in records:
        fam = _norm(r.get("familleavis_lib") or r.get("familleavis") or "")
        pub = _norm(r.get("publicationavis") or "")
        if "compte" not in fam and pub != "c" and not _first_dict(r.get("depot")):
            continue
        f = parse_filing(r)
        if f is not None:
            out.append(f)
    out.sort(key=lambda x: (x.closing_date or "", x.published or ""), reverse=True)
    return out


def describe_filings(filings: list[AccountsFiling]) -> str:
    """Phrase expliquant l'état des dépôts, pour compléter le diagnostic INPI."""
    if not filings:
        return "Aucun dépôt de comptes publié au BODACC."
    years = [f.year for f in filings if f.year]
    conf = sum(f.confidential for f in filings)
    span = ""
    if years:
        span = (
            f" (exercice {years[0]})"
            if len(set(years)) == 1
            else f" (exercices {min(years)} à {max(years)})"
        )
    head = f"{len(filings)} dépôt(s) de comptes publié(s) au BODACC{span}"
    if conf == len(filings):
        return (
            f"{head}, tous avec déclaration de confidentialité : la société a choisi de ne pas "
            "rendre ses comptes publics, il faut donc saisir les chiffres à la main."
        )
    if conf:
        return f"{head}, dont {conf} avec déclaration de confidentialité."
    return f"{head}, sans déclaration de confidentialité."


# ----------------------------------------------------------------------------- 3. cessions


_AMOUNT = re.compile(r"(\d[\d\s .,]{2,})\s*(?:€|eur\b|euros?\b)", re.IGNORECASE)
_PRICE_CONTEXT = re.compile(r"prix|moyennant|cession\s+consentie", re.IGNORECASE)


def parse_amount(raw: str) -> float:
    """Convertit « 150 000,50 », « 150.000 » ou « 150000 » en nombre."""
    s = re.sub(r"[\s ]", "", str(raw))
    if not s:
        return math.nan
    has_dot, has_comma = "." in s, "," in s
    if has_dot and has_comma:
        dec = "," if s.rindex(",") > s.rindex(".") else "."
        s = s.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif has_comma:
        s = s.replace(",", ".") if re.search(r",\d{1,2}$", s) else s.replace(",", "")
    elif has_dot:
        if not re.search(r"\.\d{1,2}$", s):
            s = s.replace(".", "")
    try:
        v = float(s)
    except ValueError:
        return math.nan
    return v if math.isfinite(v) and v > 0 else math.nan


def extract_price(text: str) -> float:
    """Prix de cession annoncé. Privilégie le montant qui suit « prix » ou « moyennant »."""
    if not text:
        return math.nan
    best = math.nan
    for m in _AMOUNT.finditer(text):
        value = parse_amount(m.group(1))
        if math.isnan(value):
            continue
        before = text[max(0, m.start() - 90) : m.start()]
        if _PRICE_CONTEXT.search(before):
            return value
        if math.isnan(best):
            best = value
    return best


@dataclass(frozen=True)
class Sale:
    date: str
    name: str
    city: str
    department: str
    category: str
    price: float
    description: str

    @property
    def year(self) -> str:
        return self.date[:4] if self.date else ""


def parse_sale(record: dict) -> Sale | None:
    acte = _first_dict(record.get("acte"))
    vente = _first_dict(acte.get("vente")) if acte else {}
    text = _raw_text(record)
    category = str(vente.get("categorie") or "").strip()
    description = str(vente.get("descriptif") or acte.get("descriptif") or "").strip()
    if not description:
        description = text[:400]
    price = extract_price(description)
    if math.isnan(price):
        price = extract_price(text)
    return Sale(
        date=_date_of(record),
        name=_company_name(record),
        city=str(record.get("ville") or "").strip(),
        department=str(record.get("numerodepartement") or "").strip(),
        category=category or "Vente ou cession",
        price=price,
        description=description[:400],
    )


def _escape(value: str) -> str:
    return str(value).replace('"', " ").replace("\\", " ").strip()


def search_sales(
    keywords: str = "",
    department: str = "",
    since: str = "",
    limit: int = 60,
    get_json: Callable[..., Any] | None = None,
) -> list[Sale]:
    """Cessions de fonds de commerce correspondant aux mots-clés (activité, enseigne...)."""
    clauses = ['familleavis_lib like "vente"']
    if keywords.strip():
        clauses.append(f'search(*, "{_escape(keywords)}")')
    if department.strip():
        clauses.append(f'numerodepartement like "{_escape(department)}"')
    if since:
        clauses.append(f"dateparution >= date'{_escape(since)}'")
    rows = fetch_records(" and ".join(clauses), limit=limit, get_json=get_json)
    sales = [s for s in (parse_sale(r) for r in rows) if s is not None]
    return sales


def price_summary(sales: list[Sale]) -> dict[str, float]:
    """Fourchette des prix de cession observés (médiane et quartiles)."""
    import numpy as np

    prices = [s.price for s in sales if s.price and math.isfinite(s.price)]
    if not prices:
        return {"n": 0}
    q1, med, q3 = np.percentile(prices, [25, 50, 75])
    return {
        "n": len(prices),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "min": float(min(prices)),
        "max": float(max(prices)),
    }


# ----------------------------------------------------------------------------- synthèse


@dataclass(frozen=True)
class CompanyNotices:
    siren: str
    collective: CollectiveStatus
    filings: list[AccountsFiling]
    count: int

    @property
    def filings_sentence(self) -> str:
        return describe_filings(self.filings)


def company_notices(siren: str, get_json: Callable[..., Any] | None = None) -> CompanyNotices:
    """Une seule requête : procédures collectives et dépôts de comptes d'une société."""
    records = company_records(siren, get_json=get_json)
    return CompanyNotices(
        siren=_clean_siren(siren),
        collective=collective_status(records),
        filings=accounts_filings(records),
        count=len(records),
    )


def default_since(years: int = 5) -> str:
    return date(max(date.today().year - years, 1990), 1, 1).isoformat()
