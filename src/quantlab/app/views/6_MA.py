"""Onglet « M&A » : valorisation d'entreprise façon banque d'affaires."""

from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantlab.app.theme import CAUTION, GAIN, INK_MUTED, LOSS, NEUTRAL, PRUSSIAN, RULE
from quantlab.buffett.provider import DataUnavailable, search_companies
from quantlab.valuation import (
    TEMPLATE_HELP,
    DCFAssumptions,
    LBOAssumptions,
    WACCInputs,
    central_value,
    default_assumptions,
    default_wacc,
    equity_bridge,
    fetch_peers,
    football_field,
    from_table,
    from_yahoo,
    implied_ranges,
    max_entry_ev,
    median_beta,
    peer_multiples,
    peers_frame,
    read_table_file,
    run_dcf,
    run_lbo,
    sensitivity,
    suggest_peers,
    template_frame,
    transaction_multiples,
    transactions_template,
)
from quantlab.valuation.bodacc import (
    BodaccError,
    company_notices,
    default_since,
    price_summary,
    search_sales,
)
from quantlab.valuation.inpi import INPIClient, INPIError, search_companies_fr

st.set_page_config(page_title="M&A · quantlab", page_icon=":material/handshake:", layout="wide")

SOURCES = [
    "Société cotée (Yahoo Finance)",
    "Saisie ou import Excel",
    "Société non cotée (INPI + BODACC)",
]


# ----------------------------------------------------------------------------- cache


@st.cache_data(ttl=3600, show_spinner="Récupération des comptes…")
def cached_company(ticker: str):
    return from_yahoo(ticker)


@st.cache_data(ttl=900, show_spinner="Recherche…")
def cached_search(q: str):
    return search_companies(q)


def inpi_credentials() -> tuple[str, str] | None:
    """Identifiants INPI lus dans les secrets Streamlit (jamais dans le code)."""
    try:
        sec = st.secrets["inpi"]
        user, pwd = sec.get("username", ""), sec.get("password", "")
    except Exception:  # noqa: BLE001 - pas de fichier de secrets
        return None
    return (user, pwd) if user and pwd else None


@st.cache_data(ttl=3600, show_spinner="Recherche des sociétés…")
def cached_fr_search(q: str):
    return search_companies_fr(q)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_bodacc(siren: str):
    return company_notices(siren)


@st.cache_data(ttl=6 * 3600, show_spinner="Recherche des cessions au BODACC…")
def cached_sales(keywords: str, department: str, since: str):
    return search_sales(keywords, department, since)


@st.cache_data(ttl=86400, show_spinner="Récupération des comptes à l'INPI…")
def cached_inpi_accounts(siren: str):
    user, pwd = inpi_credentials() or ("", "")
    return INPIClient(user, pwd).accounts(siren)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_suggest(industry_key: str, exclude: str):
    return suggest_peers(industry_key, exclude)


@st.cache_data(ttl=6 * 3600, show_spinner="Récupération des comparables…")
def cached_peers(tickers: tuple[str, ...]):
    return fetch_peers(list(tickers))


# ----------------------------------------------------------------------------- format


def m(x: float, ccy: str = "", digits: int = 1) -> str:
    if x is None or not math.isfinite(x):
        return "n/d"
    return f"{x / 1e6:,.{digits}f}".replace(",", " ") + f" M{(' ' + ccy) if ccy else ''}"


def euros(x: float, ccy: str = "") -> str:
    """Montant en unités (les cessions de fonds se comptent en milliers, pas en millions)."""
    if x is None or not math.isfinite(x):
        return "n/d"
    return f"{x:,.0f}".replace(",", " ") + (f" {ccy}" if ccy else " €")


def short_euros(x: float) -> str:
    """Montant abrégé, pour tenir dans une métrique étroite : 126 k€, 1,3 M€."""
    if x is None or not math.isfinite(x):
        return "n/d"
    if abs(x) >= 1e6:
        return f"{x / 1e6:,.1f} M€".replace(",", " ").replace(".", ",")
    return f"{x / 1e3:,.0f} k€".replace(",", " ")


def pct(x: float, digits: int = 1) -> str:
    return "n/d" if x is None or not math.isfinite(x) else f"{x:.{digits}%}"


def per_share(x: float, fin) -> str:
    if not (fin.shares and math.isfinite(fin.shares) and fin.shares > 0 and math.isfinite(x)):
        return ""
    return f"{x / fin.shares:,.2f}".replace(",", " ") + f" {fin.currency}"


def shade_table(df: pd.DataFrame) -> pd.DataFrame:
    """Dégradé papier -> bleu de Prusse, sans matplotlib (absent sur Streamlit Cloud)."""
    vals = df.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    lo, hi = (finite.min(), finite.max()) if finite.size else (0.0, 1.0)
    span = hi - lo if hi > lo else 1.0
    paper, ink = np.array([244, 246, 244]), np.array([31, 78, 121])

    def css(v: float) -> str:
        if not np.isfinite(v):
            return ""
        t = (v - lo) / span
        r, g, b = (paper + t * (ink - paper)).round().astype(int)
        return f"background-color: rgb({r},{g},{b}); color: {'white' if t > 0.55 else '#16243A'}"

    return pd.DataFrame([[css(v) for v in row] for row in vals], index=df.index, columns=df.columns)


def template_file() -> tuple[bytes, str, str]:
    """Modèle à télécharger : Excel si openpyxl est installé, sinon CSV (jamais de plantage)."""
    try:
        buf = io.BytesIO()
        template_frame().to_excel(buf, sheet_name="Comptes (M)")
        return buf.getvalue(), "modele_comptes_quantlab.xlsx", "Télécharger le modèle Excel"
    except ImportError:
        data = template_frame().to_csv(sep=";", decimal=",").encode("utf-8-sig")
        return data, "modele_comptes_quantlab.csv", "Télécharger le modèle (CSV)"


# ----------------------------------------------------------------------------- page

st.title("M&A")
st.caption(
    "Valorise une entreprise comme une banque d'affaires : DCF, multiples de comparables, "
    "transactions précédentes et LBO, réunis dans un football field. Cotée ou non, petite ou "
    "grande. Estimation indicative, pas un conseil en investissement."
)

source = st.radio("Source des comptes", SOURCES, horizontal=True)
fin = None

if source == SOURCES[0]:
    with st.form("ma_search"):
        q = st.text_input("Entreprise (nom ou ticker)", placeholder="ex. Lectra, Bonduelle, SAP")
        go_search = st.form_submit_button("Rechercher")
    if go_search:
        st.session_state["ma_query"] = q.strip()
    query = st.session_state.get("ma_query", "")
    if query:
        try:
            found = cached_search(query)
        except DataUnavailable as exc:
            st.error(str(exc))
            found = []
        if not found:
            found = [
                {"symbol": query.upper(), "name": f"Ticker saisi : {query.upper()}", "exchange": ""}
            ]
        labels = [f"{x['name']} — {x['symbol']} ({x['exchange']})" for x in found]
        pick = found[labels.index(st.selectbox("Résultats", labels))]["symbol"]
        try:
            fin = cached_company(pick)
        except ValueError as exc:
            st.error(str(exc))
    else:
        st.info("Cherche une société cotée par son nom : petites et moyennes valeurs comprises.")

elif source == SOURCES[1]:
    st.markdown(
        "Remplis le tableau (montants en millions) ou importe le modèle Excel rempli. "
        + TEMPLATE_HELP
    )
    c1, c2 = st.columns([3, 1])
    name = c1.text_input("Nom de l'entreprise", value="PME exemple")
    currency = c2.text_input("Devise", value="EUR", max_chars=3).upper()
    up = st.file_uploader("Importer un fichier (.xlsx ou .csv)", type=["xlsx", "csv"])
    tpl_data, tpl_name, tpl_label = template_file()
    st.download_button(tpl_label, tpl_data, file_name=tpl_name)
    base = template_frame()
    if up is not None:
        try:
            base = read_table_file(up.getvalue(), up.name)
        except ValueError as exc:
            st.error(str(exc))
    table = st.data_editor(base, width="stretch", key=f"ma_table_{up.name if up else 'demo'}")
    b1, b2, b3, b4, b5 = st.columns(5)
    debt = b1.number_input("Dette financière (M)", min_value=0.0, value=12.0, step=0.5)
    cash = b2.number_input("Trésorerie (M)", min_value=0.0, value=4.0, step=0.5)
    minor = b3.number_input("Minoritaires (M)", min_value=0.0, value=0.0, step=0.5)
    shares = b4.number_input("Nombre d'actions (facultatif)", min_value=0.0, value=0.0, step=1000.0)
    tax = b5.number_input("Taux d'impôt (%)", min_value=0.0, max_value=60.0, value=25.0, step=0.5)
    try:
        fin = from_table(
            table,
            name,
            debt,
            cash,
            minor,
            shares if shares > 0 else math.nan,
            tax / 100,
            currency or "EUR",
        )
    except (ValueError, KeyError) as exc:
        st.error(f"Tableau incomplet : {exc}")

else:
    creds = inpi_credentials()
    with st.form("ma_inpi"):
        fq_in = st.text_input(
            "Société française (nom ou SIREN)", placeholder="ex. Bonne Maman, 552032534"
        )
        go_fr = st.form_submit_button("Rechercher")
    if go_fr:
        st.session_state["ma_fr_query"] = fq_in.strip()
    fq = st.session_state.get("ma_fr_query", "")
    if not fq:
        st.info(
            "Recherche une PME ou une ETI française par son nom ou son SIREN : ses comptes "
            "annuels publics (déposés depuis 2017) viennent de l'INPI, et ses annonces légales "
            "du BODACC (procédures collectives, dépôts de comptes)."
            + (
                ""
                if creds
                else " Le BODACC fonctionne sans rien configurer ; pour les comptes chiffrés, "
                "ajoute tes identifiants INPI dans les secrets Streamlit."
            )
        )
    else:
        try:
            hits = cached_fr_search(fq)
        except INPIError as exc:
            st.error(str(exc))
            hits = []
        if not hits and fq:
            st.warning("Aucune société trouvée : essaie le SIREN (9 chiffres).")
        if hits:

            def hit_label(h) -> str:
                extra = (
                    f", CA {m(h.revenue)} en {h.revenue_year}" if math.isfinite(h.revenue) else ""
                )
                closed = " (fermée)" if not h.active else ""
                return f"{h.name}{closed} — SIREN {h.siren}, {h.city}{extra}"

            labels = [hit_label(h) for h in hits]
            hit = hits[labels.index(st.selectbox("Résultats", labels))]

            notices = None
            try:
                notices = cached_bodacc(hit.siren)
            except BodaccError as exc:
                st.caption(f"Annonces légales non vérifiées : {exc}")
            if notices is not None and notices.collective.alert:
                last = notices.collective.latest
                detail = f" {last.detail}" if last and last.detail else ""
                tribunal = f" ({last.tribunal})" if last and last.tribunal else ""
                warn = st.error if notices.collective.severe else st.warning
                warn(
                    f"**Procédure collective publiée au BODACC** — "
                    f"{notices.collective.headline}{tribunal}{detail} "
                    "Une valorisation classique (DCF, multiples) n'a plus de sens dans cette "
                    "situation : la valeur dépend de l'issue de la procédure."
                )

            if not creds:
                st.warning(
                    "Identifiants INPI absents : ajoute-les dans les secrets Streamlit (section "
                    "[inpi], username et password) pour récupérer les comptes."
                )
            else:
                table0 = None
                try:
                    table0, bal, notes = cached_inpi_accounts(hit.siren)
                except INPIError as exc:
                    extra = f"\n\n{notices.filings_sentence}" if notices is not None else ""
                    st.error(f"{exc}{extra}")
                if table0 is not None:
                    for note in notes:
                        st.caption(note)
                    st.markdown("Comptes publiés (en millions), modifiables avant valorisation :")
                    table = st.data_editor(table0, width="stretch", key=f"inpi_{hit.siren}")
                    b1, b2, b3, b4 = st.columns(4)

                    def nz(x: float) -> float:
                        return 0.0 if x is None or not math.isfinite(x) else round(float(x), 3)

                    debt = b1.number_input(
                        "Dette financière (M)",
                        min_value=0.0,
                        value=nz(bal.get("debt")),
                        step=0.1,
                        key=f"id_{hit.siren}",
                    )
                    cash = b2.number_input(
                        "Trésorerie (M)",
                        min_value=0.0,
                        value=nz(bal.get("cash")),
                        step=0.1,
                        key=f"ic_{hit.siren}",
                    )
                    minor = b3.number_input(
                        "Minoritaires (M)",
                        min_value=0.0,
                        value=0.0,
                        step=0.1,
                        key=f"im_{hit.siren}",
                    )
                    tax = b4.number_input(
                        "Taux d'impôt (%)", 0.0, 60.0, 25.0, 0.5, key=f"it_{hit.siren}"
                    )
                    try:
                        fin = from_table(table, hit.name, debt, cash, minor, math.nan, tax / 100)
                        fin.industry = f"SIREN {hit.siren}, code NAF {hit.naf}".strip(", ")
                    except (ValueError, KeyError) as exc:
                        st.error(f"Comptes incomplets : {exc}")

if fin is None:
    st.stop()

ccy = fin.currency
key = fin.ticker or fin.name
for note in fin.notes:
    st.caption(note)

# ----------------------------------------------------------------------------- entreprise

st.subheader(fin.name)
status = "Société cotée." if fin.listed else "Société non cotée : décote d'illiquidité appliquée."
ident = ", ".join(x for x in [fin.ticker, fin.sector, fin.industry] if x)
st.caption(f"{ident}. {status}" if ident else status)
k1, k2, k3, k4, k5 = st.columns(5)
rev, ebitda = fin.last("revenue"), fin.last("ebitda")
k1.metric(f"Chiffre d'affaires {fin.years[-1]}", m(rev, ccy))
k2.metric("EBITDA", m(ebitda, ccy), help=f"Marge d'EBITDA : {pct(ebitda / rev)}")
k2.caption(f"Marge de {pct(ebitda / rev)}")
k3.metric("Dette nette", m(fin.net_debt, ccy))
if fin.listed and math.isfinite(fin.enterprise_value):
    k4.metric("Capitalisation", m(fin.market_cap, ccy))
    k5.metric(
        "VE de marché / EBITDA", f"{fin.enterprise_value / ebitda:.1f}x" if ebitda > 0 else "n/d"
    )
else:
    k4.metric("Résultat net", m(fin.last("net_income"), ccy))
    k5.metric("Années de comptes", str(len(fin.years)))

with st.expander("Comptes historiques (en millions)"):
    hist = fin.history_frame()
    st.dataframe(
        hist.style.format(lambda v: "" if pd.isna(v) else f"{v:,.1f}".replace(",", " ")).format(
            lambda v: "" if pd.isna(v) else f"{v:.1%}", subset=pd.IndexSlice[["Marge d'EBITDA"], :]
        ),
        width="stretch",
    )

# --- comparables (chargés tôt pour le bêta du WACC)

peers_key = f"ma_peers_{key}"
if peers_key not in st.session_state:
    st.session_state[peers_key] = (
        ", ".join(cached_suggest(fin.industry_key, fin.ticker)) if fin.listed else ""
    )
loaded_key = f"ma_peers_loaded_{key}"
peers, peer_errors = [], {}
peer_tickers = tuple(
    dict.fromkeys(t.strip().upper() for t in st.session_state[peers_key].split(",") if t.strip())
)
if st.session_state.get(loaded_key) and peer_tickers:
    peers, peer_errors = cached_peers(peer_tickers)

# ----------------------------------------------------------------------------- hypothèses

defaults = default_assumptions(fin)
wdef = default_wacc(fin, median_beta(peers))
with st.sidebar:
    st.header("Projection")
    years = st.slider("Horizon (années)", 3, 10, 5, key=f"y_{key}")
    g1 = (
        st.number_input(
            "Croissance du CA, année 1 (%)",
            -20.0,
            40.0,
            round(defaults.growth_start * 100, 1),
            0.5,
            key=f"g1_{key}",
        )
        / 100
    )
    gt = st.number_input("Croissance à l'infini (%)", -1.0, 4.0, 2.0, 0.25, key=f"gt_{key}") / 100
    margin = (
        st.number_input(
            "Marge d'EBITDA (%)",
            -20.0,
            70.0,
            round(defaults.ebitda_margin * 100, 1),
            0.5,
            key=f"mg_{key}",
        )
        / 100
    )
    da = (
        st.number_input(
            "Amortissements (% du CA)",
            0.0,
            30.0,
            round(defaults.da_pct * 100, 1),
            0.5,
            key=f"da_{key}",
        )
        / 100
    )
    capex = (
        st.number_input(
            "Capex (% du CA)", 0.0, 40.0, round(defaults.capex_pct * 100, 1), 0.5, key=f"cx_{key}"
        )
        / 100
    )
    nwc = (
        st.number_input(
            "Hausse du BFR (% de la hausse du CA)",
            0.0,
            50.0,
            round(defaults.nwc_pct_of_growth * 100, 1),
            1.0,
            key=f"nwc_{key}",
        )
        / 100
    )
    tax = (
        st.number_input(
            "Taux d'impôt (%)", 0.0, 50.0, round(fin.tax_rate * 100, 1), 0.5, key=f"tx_{key}"
        )
        / 100
    )
    tv_method = st.radio(
        "Valeur terminale", ["Croissance perpétuelle", "Multiple de sortie"], key=f"tvm_{key}"
    )
    exit_mult = st.number_input(
        "Multiple de sortie (VE/EBITDA)", 1.0, 40.0, 8.0, 0.5, key=f"em_{key}"
    )

    st.header("Coût du capital (WACC)")
    rf = (
        st.number_input(
            "Taux sans risque (%)",
            0.0,
            10.0,
            3.0,
            0.1,
            key=f"rf_{key}",
            help="Rendement d'une obligation d'État à 10 ans (OAT, Bund).",
        )
        / 100
    )
    erp = (
        st.number_input("Prime de risque du marché (%)", 2.0, 10.0, 5.5, 0.25, key=f"erp_{key}")
        / 100
    )
    beta = st.number_input(
        "Bêta",
        0.2,
        3.0,
        float(wdef.beta),
        0.05,
        key=f"b_{key}_{len(peers)}",
        help="Sensibilité au marché. Pour une société non cotée : bêta médian des comparables.",
    )
    size = (
        st.number_input(
            "Prime de taille (%)",
            0.0,
            8.0,
            wdef.size_premium * 100,
            0.5,
            key=f"sp_{key}",
            help="Supplément de rendement exigé pour les petites sociétés.",
        )
        / 100
    )
    kd = (
        st.number_input(
            "Coût de la dette avant impôt (%)",
            0.5,
            15.0,
            wdef.cost_of_debt * 100,
            0.25,
            key=f"kd_{key}",
        )
        / 100
    )
    dw = (
        st.number_input(
            "Part de la dette dans le financement (%)",
            0.0,
            80.0,
            wdef.debt_weight * 100,
            1.0,
            key=f"dw_{key}",
        )
        / 100
    )

    st.header("Fonds propres")
    illiq = (
        st.number_input(
            "Décote d'illiquidité (%)",
            0.0,
            50.0,
            0.0 if fin.listed else 20.0,
            1.0,
            key=f"il_{key}",
            help="Société non cotée : plus difficile à revendre, on réduit sa valeur (15 à 30 %).",
        )
        / 100
    )
    premium = (
        st.number_input(
            "Prime de contrôle (%)",
            0.0,
            60.0,
            25.0,
            1.0,
            key=f"pc_{key}",
            help="Ce qu'un acquéreur paie en plus pour prendre le contrôle.",
        )
        / 100
    )

w = WACCInputs(rf, erp, beta, size, kd, dw, tax)
a = DCFAssumptions(
    years=years,
    growth_start=g1,
    terminal_growth=gt,
    ebitda_margin=margin,
    da_pct=da,
    capex_pct=capex,
    nwc_pct_of_growth=nwc,
    tax_rate=tax,
    terminal_method="gordon" if tv_method == "Croissance perpétuelle" else "exit_multiple",
    exit_multiple=exit_mult,
)
try:
    dcf = run_dcf(fin, a, w.wacc)
    sens = sensitivity(fin, a, w.wacc)
except ValueError as exc:
    st.error(f"Hypothèses incohérentes : {exc}")
    st.stop()

tabs = st.tabs(["Synthèse", "DCF", "Comparables", "Transactions", "LBO", "Méthode"])

# ----------------------------------------------------------------------------- DCF

with tabs[1]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "WACC",
        pct(w.wacc, 2),
        help=f"Coût des fonds propres {pct(w.cost_of_equity, 2)} "
        f"(CAPM : {pct(rf)} + {beta:.2f} x {pct(erp)} + {pct(size)} de prime de taille).",
    )
    c2.metric("Valeur d'entreprise", m(dcf.enterprise_value, ccy))
    c3.metric(
        "Part de la valeur terminale",
        pct(dcf.terminal_share, 0),
        help="Au-delà de 75 %, la valeur dépend surtout des hypothèses de long terme.",
    )
    c4.metric(
        "Multiple de sortie implicite" if a.terminal_method == "gordon" else "Croissance implicite",
        f"{dcf.implied_exit_multiple:.1f}x"
        if a.terminal_method == "gordon"
        else pct(dcf.implied_perpetual_growth, 2),
    )
    proj = dcf.projection.copy()
    money_rows = [r for r in proj.index if r not in ("Croissance du CA", "Facteur d'actualisation")]
    shown = proj.copy()
    shown.loc[money_rows] = shown.loc[money_rows] / 1e6
    st.markdown(f"**Projection des flux (en millions de {ccy})**")
    st.dataframe(
        shown.style.format(
            lambda v: f"{v:,.1f}".replace(",", " "), subset=pd.IndexSlice[money_rows, :]
        )
        .format("{:.1%}", subset=pd.IndexSlice[["Croissance du CA"], :])
        .format("{:.3f}", subset=pd.IndexSlice[["Facteur d'actualisation"], :]),
        width="stretch",
    )
    bridge = equity_bridge(dcf.enterprise_value, fin, illiq)
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("**De la valeur d'entreprise à la valeur des fonds propres**")
        steps = [
            ("Valeur d'entreprise", dcf.enterprise_value, "absolute"),
            ("Dette nette", -fin.net_debt, "relative"),
            ("Minoritaires", -fin.minorities, "relative"),
            (
                "Décote d'illiquidité",
                bridge.equity_after_discount - bridge.equity_value,
                "relative",
            ),
            ("Fonds propres", bridge.equity_after_discount, "total"),
        ]
        fig = go.Figure(
            go.Waterfall(
                x=[s[0] for s in steps],
                y=[s[1] / 1e6 for s in steps],
                measure=[s[2] for s in steps],
                increasing=dict(marker=dict(color=GAIN)),
                decreasing=dict(marker=dict(color=LOSS)),
                totals=dict(marker=dict(color=PRUSSIAN)),
                connector=dict(line=dict(color=RULE)),
                text=[f"{s[1] / 1e6:,.1f}".replace(",", " ") for s in steps],
                textposition="outside",
            )
        )
        fig.update_layout(
            height=360,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis_title=f"Millions de {ccy}",
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        label = "Croissance à l'infini" if a.terminal_method == "gordon" else "Multiple de sortie"
        st.markdown(f"**Sensibilité de la valeur d'entreprise (M) : WACC × {label.lower()}**")
        st.dataframe(
            (sens / 1e6)
            .style.format(lambda v: "n/d" if pd.isna(v) else f"{v:,.1f}".replace(",", " "))
            .apply(shade_table, axis=None),
            width="stretch",
        )
        if bridge.per_share == bridge.per_share:
            st.caption(
                f"Valeur par action selon le DCF : {per_share(bridge.equity_after_discount, fin)}."
            )

# ----------------------------------------------------------------------------- comparables

with tabs[2]:
    st.markdown(
        "Des sociétés cotées comparables (même secteur, modèle proche) servent d'étalon : on "
        "applique leurs multiples médians à la cible. Yahoo propose les grandes valeurs du "
        "secteur ; ajoute des concurrents de taille proche pour une PME."
    )
    st.text_area(
        "Tickers des comparables, séparés par des virgules",
        key=peers_key,
        placeholder="ex. LSS.PA, ALSEN.PA, BOI.PA",
    )
    if st.button("Charger les comparables", type="primary"):
        st.session_state[loaded_key] = True
        st.rerun()
    if peers:
        st.dataframe(
            peers_frame(peers)
            .set_index("Ticker")
            .style.format(
                {
                    "Capitalisation (M)": "{:,.0f}",
                    "VE (M)": "{:,.0f}",
                    "VE/EBITDA": "{:.1f}x",
                    "VE/CA": "{:.2f}x",
                    "PER": "{:.1f}x",
                    "Bêta": "{:.2f}",
                },
                na_rep="n/d",
            ),
            width="stretch",
        )
        if peer_errors:
            st.caption("Indisponibles : " + ", ".join(peer_errors))
    elif st.session_state.get(loaded_key):
        st.warning("Aucun comparable exploitable : vérifie les tickers.")
comps = implied_ranges(fin, peer_multiples(peers)) if peers else []
with tabs[2]:
    if comps:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Multiple": r.metric,
                        "Comparables retenus": r.n,
                        "1er quartile": f"{r.q1:.1f}x",
                        "Médiane": f"{r.median:.1f}x",
                        "3e quartile": f"{r.q3:.1f}x",
                        "VE implicite (médiane)": m(r.ev_mid, ccy),
                    }
                    for r in comps
                ]
            ).set_index("Multiple"),
            width="stretch",
        )
        st.caption(
            "Multiples aberrants exclus (pertes, valeurs extrêmes). Le PER donne une valeur "
            "des fonds propres, convertie en valeur d'entreprise."
        )

# ----------------------------------------------------------------------------- transactions

with tabs[3]:
    st.markdown(
        "Les multiples payés lors de rachats d'entreprises comparables intègrent une prime de "
        "contrôle. Aucune source gratuite ne les recense : saisis ceux que tu trouves dans la "
        "presse financière ou les communiqués."
    )
    deals_table = st.data_editor(
        transactions_template(), num_rows="dynamic", width="stretch", key=f"deals_{key}"
    )
deals = implied_ranges(fin, transaction_multiples(deals_table), min_count=1)
with tabs[3]:
    for r in deals:
        st.markdown(
            f"- **{r.metric}** : {r.n} transaction(s), médiane {r.median:.1f}x, valeur "
            f"d'entreprise implicite {m(r.ev_mid, ccy)}."
        )

    st.subheader("Cessions de fonds de commerce (BODACC)")
    st.markdown(
        "Les cessions de fonds de commerce sont publiées au BODACC avec leur prix. Ce sont de "
        "vraies transactions françaises, utiles pour situer une petite affaire. **L'annonce ne "
        "publie ni le chiffre d'affaires ni l'EBITDA de la cible** : on en tire une fourchette de "
        "prix, pas des multiples."
    )
    s1, s2, s3 = st.columns([3, 1, 1])
    kw = s1.text_input(
        "Activité ou enseigne", value="", placeholder="ex. boulangerie, garage", key=f"bod_kw_{key}"
    )
    dept = s2.text_input("Département", value="", placeholder="ex. 75", key=f"bod_dep_{key}")
    nb_years = s3.number_input("Années", 1, 10, 5, key=f"bod_y_{key}")
    if st.button("Chercher les cessions", key=f"bod_go_{key}"):
        st.session_state[f"bod_run_{key}"] = True
    if st.session_state.get(f"bod_run_{key}") and kw.strip():
        try:
            sales = cached_sales(kw.strip(), dept.strip(), default_since(int(nb_years)))
        except BodaccError as exc:
            st.error(str(exc))
            sales = []
        stats = price_summary(sales)
        if stats.get("n"):
            p1, p2, p3 = st.columns(3)
            p1.metric("Prix médian", euros(stats["median"]))
            p2.metric(
                "Fourchette courante",
                f"{short_euros(stats['q1'])} à {short_euros(stats['q3'])}",
                help="1er et 3e quartiles des prix observés.",
            )
            p3.metric("Cessions avec un prix", f"{stats['n']} sur {len(sales)}")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Date": s.date,
                            "Nom": s.name,
                            "Ville": s.city,
                            "Type": s.category,
                            "Prix": euros(s.price) if math.isfinite(s.price) else "non publié",
                            "Annonce": s.description,
                        }
                        for s in sales
                    ]
                ).set_index("Date"),
                width="stretch",
            )
        elif sales:
            st.info("Cessions trouvées, mais aucune ne publie de prix exploitable.")
        else:
            st.info("Aucune cession trouvée : élargis les mots-clés ou la période.")
    elif st.session_state.get(f"bod_run_{key}"):
        st.info("Saisis une activité ou une enseigne pour lancer la recherche.")

# ----------------------------------------------------------------------------- LBO

with tabs[4]:
    st.markdown(
        "Combien un fonds de private equity pourrait-il payer ? Il finance l'achat en partie par "
        "de la dette, la rembourse avec le cash de l'entreprise, puis revend au bout de quelques "
        "années. Le prix maximal dépend du rendement qu'il vise."
    )
    l1, l2, l3, l4, l5 = st.columns(5)
    lev = l1.number_input("Dette (x EBITDA)", 0.0, 8.0, 4.0, 0.25, key=f"lev_{key}")
    rate = l2.number_input("Taux de la dette (%)", 1.0, 15.0, 7.0, 0.25, key=f"lr_{key}") / 100
    hold = l3.number_input("Durée (années)", 2, min(years, 10), min(5, years), 1, key=f"lh_{key}")
    peer_med = next((r.median for r in comps if r.metric == "VE/EBITDA"), math.nan)
    lexit = l4.number_input(
        "Multiple de sortie",
        1.0,
        30.0,
        round(peer_med, 1) if math.isfinite(peer_med) else 8.0,
        0.5,
        key=f"lx_{key}_{round(peer_med, 1) if math.isfinite(peer_med) else 0}",
    )
    fees = l5.number_input("Frais (% de la VE)", 0.0, 6.0, 2.0, 0.5, key=f"lf_{key}") / 100
la = LBOAssumptions(lev, rate, int(hold), lexit, fees, tax)
lbo_range = None
if ebitda > 0:
    try:
        hi_ev = max_entry_ev(0.20, dcf, ebitda, la)
        lo_ev = max_entry_ev(0.25, dcf, ebitda, la)
        lbo_range = (lo_ev, hi_ev)
        at_dcf = run_lbo(dcf.enterprise_value, dcf, ebitda, la)
    except ValueError as exc:
        at_dcf = None
        with tabs[4]:
            st.warning(str(exc))
else:
    at_dcf = None
with tabs[4]:
    if ebitda <= 0:
        st.info("EBITDA négatif : un LBO n'est pas envisageable.")
    elif lbo_range:
        x1, x2, x3 = st.columns(3)
        x1.metric(
            "Prix max pour un TRI de 25 %",
            m(lbo_range[0], ccy),
            f"{lbo_range[0] / ebitda:.1f}x l'EBITDA" if math.isfinite(lbo_range[0]) else None,
            delta_color="off",
        )
        x2.metric(
            "Prix max pour un TRI de 20 %",
            m(lbo_range[1], ccy),
            f"{lbo_range[1] / ebitda:.1f}x l'EBITDA" if math.isfinite(lbo_range[1]) else None,
            delta_color="off",
        )
        if at_dcf is not None:
            x3.metric(
                "TRI si le fonds paie la valeur du DCF",
                pct(at_dcf.irr),
                f"multiple de mise {at_dcf.moic:.1f}x",
                delta_color="off",
            )
            sch = at_dcf.schedule / 1e6
            st.markdown(f"**Remboursement de la dette, au prix du DCF (en millions de {ccy})**")
            st.dataframe(sch.style.format(lambda v: f"{v:,.1f}".replace(",", " ")), width="stretch")

# ----------------------------------------------------------------------------- synthèse

ranges = football_field(fin, dcf.enterprise_value, sens, comps, deals, lbo_range, illiq)
low, high = central_value(ranges)
with tabs[0]:
    if math.isfinite(low):
        mid = 0.5 * (low + high)
        h1, h2, h3 = st.columns(3)
        h1.metric("Valeur des fonds propres (fourchette centrale)", f"{m(low)} à {m(high, ccy)}")
        h2.metric(
            f"Prix d'acquisition indicatif (prime de {premium:.0%})",
            m(mid * (1 + premium), ccy),
            help="Milieu de la fourchette centrale + prime de contrôle.",
        )
        if fin.listed and math.isfinite(fin.market_cap):
            h3.metric(
                "Capitalisation actuelle",
                m(fin.market_cap, ccy),
                f"{fin.market_cap / mid - 1:+.0%} vs milieu de fourchette",
                delta_color="off",
            )
        elif fin.shares == fin.shares and fin.shares > 0:
            h3.metric("Par action (milieu de fourchette)", per_share(mid, fin))
        if fin.shares == fin.shares and fin.shares > 0:
            st.caption(f"Soit {per_share(low, fin)} à {per_share(high, fin)} par action.")

    fig = go.Figure()
    names = [r.method for r in ranges][::-1]
    rr = ranges[::-1]
    colors = [
        NEUTRAL
        if r.method.startswith("Cours")
        else CAUTION
        if r.method.startswith("LBO")
        else PRUSSIAN
        for r in rr
    ]
    fig.add_bar(
        y=names,
        x=[(r.high - r.low) / 1e6 for r in rr],
        base=[r.low / 1e6 for r in rr],
        orientation="h",
        marker_color=colors,
        opacity=0.85,
        name="Fourchette",
        hovertemplate="%{y}<br>%{base:,.1f} à %{x:,.1f}<extra></extra>",
        text=[f"{r.low / 1e6:,.0f} – {r.high / 1e6:,.0f}" for r in rr],
        textposition="outside",
    )
    fig.add_scatter(
        y=names,
        x=[r.mid / 1e6 for r in rr],
        mode="markers",
        name="Valeur centrale",
        marker=dict(color="white", size=9, line=dict(color="#16243A", width=1.5)),
    )
    if math.isfinite(low):
        fig.add_vrect(x0=low / 1e6, x1=high / 1e6, fillcolor="rgba(31,78,121,0.08)", line_width=0)
    if fin.listed and math.isfinite(fin.market_cap):
        fig.add_vline(
            x=fin.market_cap / 1e6,
            line_dash="dot",
            line_color=INK_MUTED,
            annotation_text="Capitalisation",
            annotation_font_color=INK_MUTED,
        )
    fig.update_layout(
        height=120 + 55 * len(ranges),
        margin=dict(l=10, r=40, t=30, b=10),
        xaxis_title=f"Valeur des fonds propres (millions de {ccy})",
        showlegend=False,
        bargap=0.45,
    )
    st.markdown("**Football field**")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Méthode": r.method,
                    "Bas": m(r.low, ccy),
                    "Central": m(r.mid, ccy),
                    "Haut": m(r.high, ccy),
                    "Détail": r.detail,
                }
                for r in ranges
            ]
        ).set_index("Méthode"),
        width="stretch",
    )
    if not comps:
        st.caption(
            "Ajoute des comparables (onglet Comparables) et des transactions pour croiser "
            "le DCF avec le marché."
        )
    if illiq > 0:
        st.caption(f"Décote d'illiquidité de {illiq:.0%} appliquée aux méthodes fondamentales.")

with tabs[5]:
    st.markdown(
        """
**DCF.** On projette le flux disponible pour l'entreprise (EBIT après impôt + amortissements
- capex - hausse du BFR) sur l'horizon choisi, la croissance convergeant vers le taux à l'infini.
On actualise au WACC, le coût moyen du financement : coût des fonds propres (CAPM : taux sans
risque + bêta × prime de marché + prime de taille) et coût de la dette après impôt, pondérés.
La valeur terminale suit la formule de Gordon-Shapiro ou un multiple de sortie.

**Comparables.** Les multiples de sociétés cotées proches (valeur d'entreprise / EBITDA, valeur
d'entreprise / chiffre d'affaires, PER) appliqués aux chiffres de la cible. On retient la médiane
et l'écart interquartile, sans les valeurs aberrantes.

**Transactions.** Les multiples payés lors de rachats comparables : ils incluent déjà une prime
de contrôle, donc tirent souvent la valeur vers le haut.

**LBO.** Le prix maximal qu'un fonds peut payer pour obtenir un rendement de 20 à 25 % par an,
compte tenu de la dette qu'il peut lever et du cash généré. C'est souvent un plancher de prix
pour le vendeur.

**Des fonds propres à l'offre.** Valeur des fonds propres = valeur d'entreprise - dette nette -
minoritaires, moins une décote d'illiquidité pour une société non cotée. Un acquéreur paie en
général une prime de contrôle de 20 à 40 % au-dessus de la valeur standalone.

**Limites.** Le résultat dépend fortement des hypothèses (marge, croissance, WACC) : la table de
sensibilité et le football field montrent l'ampleur de l'incertitude. Les données Yahoo des petites
sociétés peuvent être incomplètes ; vérifie-les dans les rapports annuels.
"""
    )
