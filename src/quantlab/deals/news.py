"""Actualités d'une entreprise via le flux RSS de Google News, et ton des titres.

Le ton est mesuré avec un petit lexique de mots positifs et négatifs (français et anglais) :
c'est une approximation grossière, utile pour repérer une mauvaise nouvelle récente, pas une
analyse fine. Les titres sont affichés pour que tu juges toi-même.
"""

from __future__ import annotations

import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Callable
from urllib.parse import quote_plus

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={q}&hl=fr&gl=FR&ceid=FR:fr"
# Restreint aux articles financiers (évite par exemple la ville d'Orange ou les forfaits mobiles).
FINANCE_HINT = "(bourse OR action OR actionnaires OR résultats OR analystes)"
# Pages de cotation et autres titres qui ne sont pas des actualités.
NOISE = re.compile(r"cours action|cotation bourse|cours de bourse|stock price|share price", re.I)

POSITIVE = {
    "hausse",
    "bondit",
    "bond",
    "grimpe",
    "flambe",
    "record",
    "releve",
    "rehausse",
    "depasse",
    "surperforme",
    "croissance",
    "solide",
    "optimiste",
    "contrat",
    "commande",
    "rachat",
    "rachats",
    "dividende",
    "beneficiaire",
    "rebond",
    "progresse",
    "progression",
    "succes",
    "accord",
    "relevement",
    "achat",
    "surpondérer",
    "surponderer",
    "upgrade",
    "beats",
    "beat",
    "surge",
    "rally",
    "jumps",
    "soars",
    "record-high",
    "raises",
    "growth",
    "strong",
    "wins",
    "gain",
    "gains",
}
NEGATIVE = {
    "baisse",
    "chute",
    "recule",
    "recul",
    "plonge",
    "degringole",
    "avertissement",
    "abaisse",
    "perte",
    "pertes",
    "deficit",
    "enquete",
    "amende",
    "greve",
    "degrade",
    "degradation",
    "licenciement",
    "licenciements",
    "proces",
    "rappel",
    "scandale",
    "sanction",
    "inquietude",
    "decoit",
    "decevant",
    "ralentissement",
    "faillite",
    "fraude",
    "vente",
    "sous-ponderer",
    "downgrade",
    "falls",
    "plunge",
    "plunges",
    "slump",
    "drops",
    "miss",
    "misses",
    "warning",
    "lawsuit",
    "probe",
    "fine",
    "cuts",
    "loss",
    "losses",
    "weak",
    "recall",
}


@dataclass
class Headline:
    title: str
    link: str
    source: str
    published: str  # ISO 8601 ou ""
    tone: int  # -1, 0, +1


@dataclass
class NewsSummary:
    headlines: list[Headline] = field(default_factory=list)
    sentiment: float = 0.0  # moyenne des tons, de -1 à +1
    available: bool = False


def _normalize(text: str) -> list[str]:
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return re.findall(r"[a-z][a-z\-]+", t)


def headline_tone(title: str) -> int:
    words = _normalize(title)
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    return (pos > neg) - (neg > pos)


# Noms courts pour les entreprises dont le nom officiel donne de mauvais résultats de recherche.
NAME_OVERRIDES = {
    "MC.PA": "LVMH",
    "ML.PA": "Michelin",
    "SGO.PA": "Saint-Gobain",
    "OR.PA": "L'Oréal",
    "EL.PA": "EssilorLuxottica",
    "RMS.PA": "Hermès",
    "KER.PA": "Kering",
    "AI.PA": "Air Liquide",
    "SU.PA": "Schneider Electric",
    "DG.PA": "Vinci",
    "SAF.PA": "Safran",
    "AIR.PA": "Airbus",
    "CS.PA": "AXA",
    "ACA.PA": "Crédit Agricole",
    "GLE.PA": "Société Générale",
    "STLAP.PA": "Stellantis",
    "STMPA.PA": "STMicroelectronics",
    "URW.PA": "Unibail-Rodamco-Westfield",
    "MT.AS": "ArcelorMittal",
    "VOW3.DE": "Volkswagen",
    "MBG.DE": "Mercedes-Benz",
    "MUV2.DE": "Munich Re",
    "DB1.DE": "Deutsche Börse",
    "AD.AS": "Ahold Delhaize",
    "RACE.MI": "Ferrari",
}
_LEGAL = re.compile(
    r"\b(S\.?A\.?|SE|S\.E\.?|N\.V\.?|NV|AG|SpA|S\.p\.A\.?|PLC|SCA|Societe Europeenne|"
    r"Société Européenne|Group|Groupe|Holding|Compagnie de|Compagnie|Société)\b\.?",
    re.IGNORECASE,
)


def search_query(name: str, ticker: str = "") -> str:
    """Nom court pour la recherche d'actualités."""
    if ticker in NAME_OVERRIDES:
        return NAME_OVERRIDES[ticker]
    head = re.split(r",| - ", name)[0]
    clean = re.sub(r"\s+", " ", _LEGAL.sub(" ", head)).strip(" ,.-")
    words = clean.split()
    if words and words[0].isupper() and len(words[0]) >= 3:
        return words[0]  # sigle : LVMH, AXA, BNP...
    return " ".join(words[:3]) or name


def parse_rss(xml_text: str, limit: int = 8) -> list[Headline]:
    root = ET.fromstring(xml_text)
    out = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if not title or NOISE.search(title):
            continue
        source = (item.findtext("source") or "").strip()
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        pub = item.findtext("pubDate") or ""
        try:
            pub = parsedate_to_datetime(pub).isoformat()
        except (TypeError, ValueError):
            pub = ""
        out.append(Headline(title, item.findtext("link") or "", source, pub, headline_tone(title)))
        if len(out) >= limit:
            break
    return out


def _http_get(url: str) -> str:
    import requests

    r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0 (quantlab)"})
    r.raise_for_status()
    return r.text


def fetch_news(
    name: str,
    ticker: str = "",
    days: int = 7,
    limit: int = 8,
    get: Callable[[str], str] | None = None,
) -> NewsSummary:
    """Titres récents (sur `days` jours) et ton moyen. Ne lève jamais : renvoie vide si échec."""
    get = get or _http_get
    q = quote_plus(f"{search_query(name, ticker)} {FINANCE_HINT} when:{days}d")
    try:
        heads = parse_rss(get(GOOGLE_NEWS_RSS.format(q=q)), limit=limit)
    except Exception:  # noqa: BLE001 - les actus sont un bonus
        return NewsSummary()
    tones = [h.tone for h in heads]
    return NewsSummary(heads, sum(tones) / len(tones) if tones else 0.0, available=True)
