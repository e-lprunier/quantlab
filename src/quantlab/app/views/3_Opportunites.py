"""Page Streamlit : scanner d'opportunités PEA (fondamentaux Buffett + analyse technique)."""

from __future__ import annotations

import math
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from quantlab.app.components import ZONE_ICON, render_quality
from quantlab.buffett import DCFParams
from quantlab.buffett.provider import fetch_fundamentals
from quantlab.indicators import bollinger, macd, rsi, sma
from quantlab.opportunities import UNIVERSES, Category, fetch_all, fetch_ohlcv, screen

st.set_page_config(
    page_title="Opportunités · quantlab", page_icon=":material/radar:", layout="wide"
)

SCAN_TTL_SECONDS = 6 * 3600
SIGNAL_ICON = {"Bon moment": "🟢 Bon moment", "Neutre": "🟡 Neutre", "Attendre": "🔴 Attendre"}

INDICATORS_HELP = """
- **Moyennes mobiles (50 et 200 jours)** : la moyenne des cours sur une période. Cours au-dessus
  de la moyenne 200 j = tendance de fond haussière. Moyenne 50 j au-dessus de la 200 j
  (« golden cross ») = la tendance s'accélère. *Utilisé (tendance, 25 pts).*
- **Momentum 12-1** : performance sur 12 mois en ignorant le dernier mois. Les actions qui ont
  monté ont tendance à continuer un temps : c'est l'un des effets les mieux documentés.
  *Utilisé (15 pts).*
- **MACD** : écart entre une moyenne rapide (12 j) et une lente (26 j), comparé à sa propre
  moyenne (signal). MACD au-dessus du signal = l'élan haussier se renforce. *Utilisé (20 pts).*
- **RSI (14 jours)** : mesure la vitesse des hausses et des baisses, de 0 à 100. Au-dessus de 70
  = suracheté (a beaucoup monté), sous 30 = survendu. Un RSI entre 30 et 50 dans une tendance
  haussière = un repli, souvent un meilleur moment d'achat. *Utilisé (timing, 15 pts).*
- **Bandes de Bollinger** : une moyenne 20 j et deux bandes à ±2 écarts-types. Près de la bande
  basse = cours bas par rapport à ses dernières semaines. *Utilisé (timing, 10 pts).*
- **Stochastique** : position du cours entre le plus bas et le plus haut des 14 derniers jours.
  Sous 20 = proche du plus bas récent. *Utilisé (timing, 5 pts).*
- **Volume** : la part du volume échangé les jours de hausse. Des hausses avec beaucoup de volume
  sont plus solides. *Utilisé (10 pts).*
- **Supports et résistances** : niveaux où le cours a souvent rebondi ou buté. Très subjectifs
  quand on les trace à la main : on affiche seulement le plus bas et le plus haut des 60 derniers
  jours, comme repères. *Affiché, pas noté.*
- **Fibonacci** : niveaux de retracement (38,2 %, 61,8 %…) tirés d'une suite mathématique. Peu de
  preuves qu'ils fonctionnent au-delà de l'effet « tout le monde les regarde ». *Pas utilisé.*

Dans une tendance baissière, les points de timing sont divisés par deux : une action survendue qui
chute peut continuer de chuter. Aucun indicateur ne prédit l'avenir : ils aident à choisir le
moment, les fondamentaux restent le filtre principal.
"""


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
    bar.progress(1.0, text="Récupération des cours sur 2 ans…")
    try:
        ohlcv = fetch_ohlcv(list(fundamentals)) if fundamentals else {}
    except Exception:  # noqa: BLE001 - l'analyse technique est un bonus
        ohlcv = {}
    bar.empty()
    cache[tickers] = (fundamentals, errors, ohlcv, datetime.now())
    return cache[tickers]


def money(x: float, ccy: str) -> str:
    return "n/d" if x is None or math.isnan(x) else f"{x:,.2f} {ccy}".replace(",", " ")


def num(x, fmt: str) -> str:
    return "n/d" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


def to_frame(rows) -> pd.DataFrame:
    data = []
    for o in rows:
        t = o.tech
        data.append(
            {
                "Entreprise": o.name,
                "Ticker": o.ticker,
                "Score global": num(o.global_score, ".0f"),
                "Buffett /100": "n/a" if o.fundamental_score is None else o.fundamental_score,
                "Technique /100": "n/d" if t is None else t.score,
                "Moment": "n/d" if t is None else SIGNAL_ICON[t.signal],
                "Cours": money(o.price, o.currency),
                "Prix d'achat max": money(o.buy_price, o.currency),
                "Plus bas 60 j": "n/d" if t is None else money(t.support_60d, o.currency),
                "Potentiel": num(o.upside, "+.0%"),
                "RSI": "n/d" if t is None else num(t.rsi, ".0f"),
                "Tendance": "n/d" if t is None else ("↗" if t.above_ma200 else "↘"),
                "Piotroski": (
                    "n/d"
                    if o.quality is None or o.quality.piotroski.score is None
                    else f"{o.quality.piotroski.score}/9"
                ),
                "Altman": (
                    "n/d"
                    if o.quality is None or math.isnan(o.quality.altman.z)
                    else f"{ZONE_ICON[o.quality.altman.zone]} {o.quality.altman.z:.1f}"
                ),
                "Commentaire": o.reason + (" · données incomplètes" if o.data_gaps else ""),
            }
        )
    return pd.DataFrame(data).set_index("Entreprise") if data else pd.DataFrame()


def detail_chart(df: pd.DataFrame, name: str) -> go.Figure:
    c = df["Close"].dropna().iloc[-260:]
    full = df["Close"].dropna()
    bb = bollinger(full).reindex(c.index)
    m = macd(full).reindex(c.index)
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.2, 0.2],
        vertical_spacing=0.04,
        subplot_titles=(name, "RSI (14 j)", "MACD"),
    )
    fig.add_scatter(x=c.index, y=bb["upper"], line=dict(width=0), showlegend=False, row=1, col=1)
    fig.add_scatter(
        x=c.index,
        y=bb["lower"],
        fill="tonexty",
        fillcolor="rgba(31,78,121,0.08)",
        line=dict(width=0),
        name="Bandes de Bollinger",
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=c.index, y=c, name="Cours", line=dict(color="#16243A", width=1.8), row=1, col=1
    )
    fig.add_scatter(
        x=c.index,
        y=sma(full, 50).reindex(c.index),
        name="Moyenne 50 j",
        line=dict(color="#1F4E79", width=1.3),
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=c.index,
        y=sma(full, 200).reindex(c.index),
        name="Moyenne 200 j",
        line=dict(color="#A86A12", width=1.3),
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=c.index,
        y=rsi(full).reindex(c.index),
        name="RSI",
        line=dict(color="#6B4C8A"),
        row=2,
        col=1,
    )
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line_dash="dot", line_color="#9AA5A0", row=2, col=1)
    fig.add_bar(
        x=c.index,
        y=m["hist"],
        name="Histogramme MACD",
        marker_color=["#1D7A4E" if v >= 0 else "#B3261E" for v in m["hist"].fillna(0)],
        row=3,
        col=1,
    )
    fig.add_scatter(
        x=c.index, y=m["macd"], name="MACD", line=dict(color="#16243A", width=1), row=3, col=1
    )
    fig.add_scatter(
        x=c.index, y=m["signal"], name="Signal", line=dict(color="#A86A12", width=1), row=3, col=1
    )
    fig.update_layout(
        height=680, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.05)
    )
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig


# ----------------------------------------------------------------------------- page

st.title("Opportunités")
st.caption(
    "Scanne un univers d'actions éligibles au PEA. Les **fondamentaux** (méthode Buffett) disent "
    "quoi acheter et à quel prix maximum ; l'**analyse technique** (moyennes mobiles, MACD, RSI, "
    "Bollinger, stochastique, volume) dit si c'est le bon moment. **Outil de tri pour savoir quoi "
    "étudier, pas un conseil en investissement.**"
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
    weight = (
        st.slider(
            "Poids des fondamentaux dans le score global (%)",
            0,
            100,
            60,
            10,
            help="Le reste vient de l'analyse technique.",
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
    if st.button("Forcer un nouveau scan"):
        st.session_state.pop("scan_cache", None)

if not tickers:
    st.info("Ajoute au moins un ticker dans la barre latérale.")
    st.stop()

if "scan_requested" not in st.session_state:
    st.session_state.scan_requested = False
if st.button(f"Scanner {len(tickers)} actions", type="primary"):
    st.session_state.scan_requested = True
if not st.session_state.scan_requested:
    st.info(
        "Lance le scan quand tu veux : il interroge Yahoo Finance pour chaque action "
        "(environ 1 minute pour 40 actions). Les résultats restent en mémoire 6 heures."
    )
    with st.expander("Les indicateurs expliqués"):
        st.markdown(INDICATORS_HELP)
    st.stop()

fundamentals, errors, ohlcv, scanned = run_scan(tickers)
results = screen(
    fundamentals,
    ohlcv,
    margin=margin,
    weight=weight,
    dcf=DCFParams(discount=discount, growth=growth, terminal_growth=terminal),
)
if only_uptrend:
    results = [o for o in results if o.tech is not None and o.tech.above_ma200]
by_cat = {c: [o for o in results if o.category == c] for c in Category}
good_timing = [
    o
    for o in by_cat[Category.OPPORTUNITY] + by_cat[Category.WATCH]
    if o.tech is not None and o.tech.signal == "Bon moment"
]

st.caption(
    f"Scan du {scanned:%d/%m/%Y %H:%M} · {len(fundamentals)} actions analysées sur {len(tickers)}."
)
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("🟢 Opportunités", len(by_cat[Category.OPPORTUNITY]))
m2.metric("🟠 À surveiller", len(by_cat[Category.WATCH]))
m3.metric(
    "Bon moment technique",
    len(good_timing),
    help="Opportunités ou actions à surveiller avec un score technique ≥ 65.",
)
m4.metric("🔵 Trop chères", len(by_cat[Category.EXPENSIVE]))
m5.metric("🔴 Écartées", len(by_cat[Category.REJECTED]))

st.subheader("🟢 Opportunités actuelles")
if by_cat[Category.OPPORTUNITY]:
    st.markdown(
        "Passent les 3 tests Buffett **et** se paient sous le prix d'achat max, classées par score "
        "global. La colonne « Moment » donne l'avis technique : 🟢 bon moment, 🟡 neutre, "
        "🔴 attendre un meilleur point d'entrée."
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
    st.dataframe(to_frame(by_cat[Category.REJECTED]), width="stretch")
with st.expander(
    f"⚪ Banques et assurances : score technique seul ({len(by_cat[Category.NOT_APPLICABLE])})"
):
    st.dataframe(to_frame(by_cat[Category.NOT_APPLICABLE]), width="stretch")
if errors:
    with st.expander(f"⚠️ Données indisponibles ({len(errors)})"):
        for t, e in errors.items():
            st.caption(f"**{t}** : {e}")

st.subheader("Détail d'une action")
detailed = [o for o in results if o.ticker in ohlcv]
if detailed:
    labels = [f"{o.name} ({o.ticker}) · {o.category.value}" for o in detailed]
    pick = detailed[labels.index(st.selectbox("Action", labels))]
    t = pick.tech
    left, right = st.columns([3, 1])
    left.plotly_chart(detail_chart(ohlcv[pick.ticker], pick.name), width="stretch")
    with right:
        st.metric("Score global", num(pick.global_score, ".0f"))
        if t is not None:
            st.markdown(f"**Moment : {SIGNAL_ICON[t.signal]}** ({t.score}/100)")
            for label, (pts, mx) in t.components.items():
                st.progress(min(pts / mx, 1.0), text=f"{label} : {pts:.0f}/{mx}")
            st.caption(
                f"RSI {num(t.rsi, '.0f')} · cours {'au-dessus' if t.above_ma200 else 'en dessous'} "
                f"de la moyenne 200 j · momentum 12-1 {num(t.momentum_12_1, '+.0%')} · "
                f"plus bas / haut 60 j : {money(t.support_60d, pick.currency)} / "
                f"{money(t.resistance_60d, pick.currency)}"
            )
        else:
            st.caption("Historique trop court pour l'analyse technique (moins de 200 séances).")
        st.caption(f"Prix d'achat max : {money(pick.buy_price, pick.currency)}")
    if pick.quality is not None and pick.fundamental_score is not None:
        render_quality(pick.quality)
else:
    st.caption("Cours indisponibles : pas d'analyse technique pour ce scan.")

with st.expander("Les indicateurs expliqués"):
    st.markdown(INDICATORS_HELP)

frames = [to_frame(by_cat[c]).assign(Catégorie=c.value) for c in Category if by_cat[c]]
if frames:
    st.download_button(
        "Télécharger le récap (CSV)",
        pd.concat(frames).to_csv().encode("utf-8-sig"),
        file_name=f"opportunites_{datetime.now():%Y%m%d}.csv",
        mime="text/csv",
    )
st.caption(
    "Pour creuser une entreprise, ouvre la page « Méthode Buffett ». Hypothèses par défaut "
    "prudentes (croissance nulle) : les entreprises en forte croissance paraîtront chères."
)
