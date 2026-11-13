"""Page Streamlit : analyse « méthode Buffett » d'une action, données Yahoo Finance à la demande."""

from __future__ import annotations

import math

import plotly.graph_objects as go
import streamlit as st

from quantlab.app.components import render_quality
from quantlab.buffett import DCFParams, Report, Status, analyze
from quantlab.buffett.provider import DataUnavailable, fetch_fundamentals, search_companies
from quantlab.quality import quality_report

st.set_page_config(
    page_title="Méthode Buffett · quantlab", page_icon=":material/account_balance:", layout="wide"
)

DECISION_STYLE = {
    "ACHETER": ("#1D7A4E", "✅"),
    "SURVEILLER": ("#A86A12", "👀"),
    "ÉVITER": ("#B3261E", "⛔"),
    "NON APPLICABLE": ("#5E6B78", "➖"),
}
STATUS_ICON = {Status.PASS: "🟢", Status.WARN: "🟠", Status.FAIL: "🔴", Status.NA: "⚪"}


@st.cache_data(ttl=900, show_spinner="Recherche de l'entreprise…")
def cached_search(query: str) -> list[dict]:
    return search_companies(query)


@st.cache_data(ttl=900, show_spinner="Récupération des données Yahoo Finance…")
def cached_fundamentals(ticker: str):
    return fetch_fundamentals(ticker)


def fmt(v: float, suffix: str = "", digits: int = 2) -> str:
    return (
        "n/d"
        if v is None or (isinstance(v, float) and math.isnan(v))
        else f"{v:,.{digits}f}{suffix}"
    )


def history_chart(report: Report) -> go.Figure:
    fig = go.Figure()
    colors = {"Bénéfice net": "#1F4E79", "Free cash flow": "#A86A12"}
    for label, values in report.history.items():
        fig.add_bar(
            x=report.years,
            y=[None if v is None or math.isnan(v) else v / 1e9 for v in values],
            name=label,
            marker_color=colors.get(label),
        )
    fig.add_hline(y=0, line_color="#5E6B78", line_width=1)
    fig.update_layout(
        barmode="group",
        height=340,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title=f"Md {report.currency}",
        xaxis=dict(type="category"),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def price_vs_value_chart(report: Report) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=["Cours", "Valeur Buffett"],
            y=[report.price, report.intrinsic_value],
            marker_color=["#5E6B78", "#1D7A4E" if report.intrinsic_value > 0 else "#B3261E"],
            text=[fmt(report.price), fmt(report.intrinsic_value)],
            textposition="outside",
        )
    )
    fig.add_hline(y=0, line_color="#5E6B78", line_width=1)
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title=f"{report.currency} par action",
        showlegend=False,
    )
    return fig


def render(report: Report) -> None:
    color, icon = DECISION_STYLE.get(report.decision, ("#5E6B78", ""))
    st.markdown(f"### {report.name} · `{report.ticker}`")

    head_l, head_r = st.columns([1, 3])
    with head_l:
        st.markdown(
            f"<div style='background:{color};color:white;padding:18px;border-radius:12px;"
            f"text-align:center'><div style='font-size:14px;opacity:.9'>Décision</div>"
            f"<div style='font-size:30px;font-weight:700'>{icon} {report.decision}</div>"
            + (
                f"<div style='font-size:20px;margin-top:4px'>Score {report.score}/100</div>"
                if report.tests
                else ""
            )
            + "</div>",
            unsafe_allow_html=True,
        )
    with head_r:
        st.markdown(f"**{report.verdict}**")
        for note in report.notes:
            st.caption(f"ℹ️ {note}")

    if not report.tests:
        return

    st.subheader("Les 3 tests")
    cols = st.columns(3)
    for col, t in zip(cols, report.tests):
        with col, st.container(border=True):
            st.markdown(f"**{STATUS_ICON[t.status]} {t.name}** · {t.status.value}")
            st.caption(t.detail)
            st.progress(t.points / 20, text=f"{t.points}/20 pts")

    st.subheader("Prix et vraie valeur")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cours", fmt(report.price, f" {report.currency}"))
    m2.metric("Valeur Buffett / action", fmt(report.intrinsic_value, f" {report.currency}"))
    m3.metric(
        "Marge de sécurité",
        "n/d" if math.isnan(report.margin_of_safety) else f"{report.margin_of_safety:.0%}",
        help="(valeur - cours) / valeur. Positive = le cours est sous la valeur estimée.",
    )
    m4.metric(
        "Prix / actif net (P/B)",
        fmt(report.price_to_book),
        help=(
            "Capitalisation / (actifs - dettes). "
            "< 1 : la Bourse valorise l'entreprise sous ses comptes."
        ),
    )
    st.caption(f"Marge de sécurité : {report.valuation_points}/40 pts.")

    left, right = st.columns(2)
    left.plotly_chart(history_chart(report), width="stretch")
    right.plotly_chart(price_vs_value_chart(report), width="stretch")


# ----------------------------------------------------------------------------- page

st.title("Méthode Buffett")
st.caption(
    "Trois tests (bénéfices, cash, dette), puis la valeur de l'entreprise comparée à son cours. "
    "Données Yahoo Finance récupérées au moment de la recherche. "
    "**Outil pédagogique, pas un conseil en investissement.**"
)

with st.sidebar:
    st.header("Hypothèses de valorisation")
    discount = st.slider("Taux d'actualisation (%)", 6.0, 15.0, 10.0, 0.5) / 100
    growth = st.slider("Croissance annuelle du cash (%)", -5.0, 10.0, 0.0, 0.5) / 100
    terminal = st.slider("Croissance à l'infini (%)", 0.0, 3.0, 2.0, 0.25) / 100
    fcf_years = st.slider("Années de FCF moyennées", 1, 4, 3)
    if st.button("Rafraîchir les données"):
        st.cache_data.clear()

with st.form("search"):
    query = st.text_input(
        "Entreprise (nom ou ticker)", placeholder="ex. Stellantis, LVMH, AAPL, TTE.PA"
    )
    submitted = st.form_submit_button("Rechercher")

if submitted:
    st.session_state["buffett_query"] = query.strip()

q = st.session_state.get("buffett_query", "")
if q:
    try:
        matches = cached_search(q)
    except DataUnavailable as exc:
        st.error(str(exc))
        matches = []
    if not matches:
        st.warning("Aucun résultat. Essaie le ticker exact (ex. `MC.PA` pour LVMH).")
        matches = [{"symbol": q.upper(), "name": f"Ticker saisi : {q.upper()}", "exchange": ""}]

    labels = [f"{m['name']} — {m['symbol']} ({m['exchange']})" for m in matches]
    choice = st.selectbox("Résultats", labels)
    symbol = matches[labels.index(choice)]["symbol"]

    try:
        fundamentals = cached_fundamentals(symbol)
    except DataUnavailable as exc:
        st.error(str(exc))
    else:
        render(
            analyze(
                fundamentals,
                DCFParams(
                    discount=discount, growth=growth, terminal_growth=terminal, fcf_years=fcf_years
                ),
            )
        )
        if "financial" not in fundamentals.sector.lower():
            render_quality(quality_report(fundamentals))
else:
    st.info("Saisis le nom d'une entreprise pour lancer l'analyse.")
