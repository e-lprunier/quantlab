"""Page Streamlit : scanner d'opportunités sur un univers éligible PEA."""

from __future__ import annotations

import math
from datetime import datetime

import pandas as pd
import streamlit as st

from quantlab.buffett import DCFParams
from quantlab.buffett.provider import fetch_fundamentals
from quantlab.opportunities import UNIVERSES, Category, fetch_all, fetch_closes, screen

st.set_page_config(page_title="Opportunités · quantlab", page_icon="🎯", layout="wide")

CATEGORY_STYLE = {
    Category.OPPORTUNITY: "🟢",
    Category.WATCH: "🟠",
    Category.EXPENSIVE: "🔵",
    Category.REJECTED: "🔴",
    Category.NOT_APPLICABLE: "⚪",
}


SCAN_TTL_SECONDS = 6 * 3600


def run_scan(tickers: tuple[str, ...]):
    """Scan avec barre de progression ; résultat gardé 6 h dans la session."""
    cache = st.session_state.setdefault("scan_cache", {})
    hit = cache.get(tickers)
    if hit and (datetime.now() - hit[-1]).total_seconds() < SCAN_TTL_SECONDS:
        return hit

    bar = st.progress(0.0, text="Récupération des comptes sur Yahoo Finance…")

    def progress(i: int, n: int) -> None:
        bar.progress(i / n, text=f"Comptes récupérés : {i}/{n}")

    fundamentals, errors = fetch_all(list(tickers), fetch_fundamentals, on_progress=progress)
    bar.progress(1.0, text="Récupération des cours sur 1 an…")
    try:
        closes = fetch_closes(list(fundamentals)) if fundamentals else None
    except Exception:  # noqa: BLE001 - la tendance est un bonus, le scan reste utilisable
        closes = None
    bar.empty()
    cache[tickers] = (fundamentals, errors, closes, datetime.now())
    return cache[tickers]


def money(x: float, ccy: str) -> str:
    return "n/d" if x is None or math.isnan(x) else f"{x:,.2f} {ccy}".replace(",", " ")


def to_frame(rows, with_reason: bool = False) -> pd.DataFrame:
    data = []
    for o in rows:
        t = o.trend
        d = {
            "Entreprise": o.name,
            "Ticker": o.ticker,
            "Cours": money(o.price, o.currency),
            "Prix d'achat max": money(o.buy_price, o.currency),
            "Vraie valeur": money(o.intrinsic_value, o.currency),
            "Potentiel": "n/d" if math.isnan(o.upside) else f"{o.upside:+.0%}",
            "Score /100": o.score,
            "Tendance": (
                "n/d"
                if t is None or t.above_ma200 is None
                else ("↗ haussière" if t.above_ma200 else "↘ baissière")
            ),
            "Perf. 6 mois": "n/d" if t is None else f"{t.momentum_6m:+.0%}",
        }
        if with_reason or o.data_gaps:
            d["Commentaire"] = o.reason + (" · données incomplètes" if o.data_gaps else "")
        else:
            d["Commentaire"] = o.reason
        data.append(d)
    return pd.DataFrame(data).set_index("Entreprise") if data else pd.DataFrame()


# ----------------------------------------------------------------------------- page

st.title("🎯 Opportunités")
st.caption(
    "Scanne un univers d'actions éligibles au PEA avec la méthode Buffett et te dit lesquelles "
    "se paient actuellement sous leur prix d'achat maximum. **Outil de tri pour savoir quoi "
    "étudier, pas un conseil en investissement** : vérifie toujours une entreprise avant d'acheter."
)

with st.sidebar:
    st.header("1. Univers")
    universe = st.selectbox("Liste d'actions", list(UNIVERSES))
    raw = st.text_area(
        "Tickers (modifiables)",
        value=", ".join(UNIVERSES[universe]),
        height=160,
        key=f"univ_{universe}",
        help="Liste indicative : la composition des indices change. Ajoute ou retire des tickers.",
    )
    tickers = tuple(dict.fromkeys(t.strip().upper() for t in raw.split(",") if t.strip()))
    st.caption(
        "PEA : actions de sociétés dont le siège est dans l'UE ou l'EEE. "
        "Vérifie l'éligibilité auprès de ton courtier."
    )

    st.header("2. Exigences")
    margin = (
        st.slider(
            "Marge de sécurité (%)",
            10,
            50,
            30,
            5,
            help="Prix d'achat max = vraie valeur x (1 - marge de sécurité).",
        )
        / 100
    )
    only_uptrend = st.checkbox(
        "Seulement les tendances haussières",
        value=False,
        help="Garde uniquement les actions au-dessus de leur moyenne 200 jours.",
    )

    st.header("3. Valorisation")
    discount = st.slider("Taux d'actualisation (%)", 6.0, 15.0, 10.0, 0.5) / 100
    growth = st.slider("Croissance annuelle du cash (%)", -5.0, 10.0, 0.0, 0.5) / 100
    terminal = st.slider("Croissance à l'infini (%)", 0.0, 3.0, 2.0, 0.25) / 100
    if st.button("🔄 Forcer un nouveau scan"):
        st.session_state.pop("scan_cache", None)

if not tickers:
    st.info("Ajoute au moins un ticker dans la barre latérale.")
    st.stop()

if "scan_requested" not in st.session_state:
    st.session_state.scan_requested = False
if st.button(f"🔍 Scanner {len(tickers)} actions", type="primary"):
    st.session_state.scan_requested = True
if not st.session_state.scan_requested:
    st.info(
        "Lance le scan quand tu veux : il interroge Yahoo Finance pour chaque action "
        "(environ 1 minute pour 40 actions). Les résultats restent en mémoire 6 heures."
    )
    st.stop()

fundamentals, errors, closes, scanned = run_scan(tickers)
scanned_at = scanned.strftime("%d/%m/%Y %H:%M")
results = screen(
    fundamentals,
    closes,
    margin=margin,
    dcf=DCFParams(discount=discount, growth=growth, terminal_growth=terminal),
)
if only_uptrend:
    results = [
        o
        for o in results
        if o.category != Category.OPPORTUNITY or (o.trend and o.trend.above_ma200)
    ]

by_cat = {c: [o for o in results if o.category == c] for c in Category}

st.caption(f"Scan du {scanned_at} · {len(fundamentals)} actions analysées sur {len(tickers)}.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("🟢 Opportunités", len(by_cat[Category.OPPORTUNITY]))
m2.metric("🟠 À surveiller", len(by_cat[Category.WATCH]))
m3.metric("🔵 Trop chères", len(by_cat[Category.EXPENSIVE]))
m4.metric("🔴 Écartées", len(by_cat[Category.REJECTED]))

st.subheader("🟢 Opportunités actuelles")
if by_cat[Category.OPPORTUNITY]:
    st.markdown(
        "Entreprises qui passent les 3 tests **et** dont le cours est sous le prix d'achat max. "
        "Le prix d'achat max est le prix à ne pas dépasser pour garder ta marge de sécurité."
    )
    st.dataframe(to_frame(by_cat[Category.OPPORTUNITY]), width="stretch")
else:
    st.info(
        "Aucune opportunité avec ces exigences. C'est fréquent quand le marché est cher : "
        "regarde la liste « à surveiller » ou baisse un peu la marge de sécurité."
    )

st.subheader("🟠 À surveiller")
st.caption(
    "Solides et sous leur vraie valeur, mais pas assez décotées : "
    "à étudier si le cours baisse jusqu'au prix d'achat max."
)
if by_cat[Category.WATCH]:
    st.dataframe(to_frame(by_cat[Category.WATCH]), width="stretch")
else:
    st.write("Aucune.")

with st.expander(f"🔵 Trop chères ({len(by_cat[Category.EXPENSIVE])})"):
    st.dataframe(to_frame(by_cat[Category.EXPENSIVE]), width="stretch")
with st.expander(f"🔴 Écartées ({len(by_cat[Category.REJECTED])})"):
    st.dataframe(to_frame(by_cat[Category.REJECTED], with_reason=True), width="stretch")
with st.expander(
    f"⚪ Non applicables : banques et assurances ({len(by_cat[Category.NOT_APPLICABLE])})"
):
    st.write(
        ", ".join(f"{o.name} ({o.ticker})" for o in by_cat[Category.NOT_APPLICABLE]) or "Aucune."
    )
if errors:
    with st.expander(f"⚠️ Données indisponibles ({len(errors)})"):
        for t, e in errors.items():
            st.caption(f"**{t}** : {e}")

csv = pd.concat(
    [to_frame(by_cat[c], with_reason=True).assign(Catégorie=c.value) for c in Category if by_cat[c]]
)
st.download_button(
    "📥 Télécharger le récap (CSV)",
    csv.to_csv().encode("utf-8-sig"),
    file_name=f"opportunites_{datetime.now():%Y%m%d}.csv",
    mime="text/csv",
)
st.caption(
    "Pour creuser une entreprise, ouvre la page « Methode Buffett » et cherche son nom. "
    "Hypothèses par défaut prudentes (croissance nulle) : les entreprises en forte croissance "
    "paraîtront chères, ajuste la croissance si tu as une conviction argumentée."
)
