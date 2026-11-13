"""Onglet « Pricer d'options » : prix, grecques, volatilité implicite, comparaison des méthodes."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantlab.app.theme import (
    CAUTION,
    GAIN,
    INK_MUTED,
    LOSS,
    NEUTRAL,
    PRUSSIAN,
    PRUSSIAN_BAND_LIGHT,
    RULE,
)
from quantlab.options import (
    OptionSpec,
    binomial,
    bs_greeks,
    bs_price,
    compare_methods,
    exercise_probability,
    fetch_underlying,
    greeks,
    implied_vol,
    intrinsic,
    monte_carlo,
    parity_gap,
    price,
    sample_paths,
)

st.set_page_config(
    page_title="Pricer d'options · quantlab", page_icon=":material/functions:", layout="wide"
)

GREEK_HELP = {
    "Delta": "Variation du prix de l'option quand le sous-jacent monte de 1. "
    "Proche de la probabilité de finir dans la monnaie.",
    "Gamma": "Variation du delta quand le sous-jacent monte de 1 : la courbure. "
    "Maximal près du prix d'exercice et juste avant l'échéance.",
    "Vega": "Variation du prix quand la volatilité monte de 1 point (ex. 20 % → 21 %).",
    "Theta": "Variation du prix en un jour, tout le reste égal : l'usure du temps.",
    "Rho": "Variation du prix quand le taux sans risque monte de 1 point.",
}


# ----------------------------------------------------------------------------- calculs (cache)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_price_and_greeks(o: OptionSpec, steps: int):
    return price(o, steps), greeks(o, steps)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_curve_today(o: OptionSpec, spots: tuple[float, ...], steps: int) -> np.ndarray:
    s = np.array(spots)
    if o.style == "european":
        return np.asarray(bs_price(o, s))
    return np.array([binomial(o.with_(spot=x), steps).price for x in s])


@st.cache_data(show_spinner=False, max_entries=32)
def cached_greek_curves(o: OptionSpec, spots: tuple[float, ...], steps: int) -> pd.DataFrame:
    s = np.array(spots)
    if o.style == "european":
        g = bs_greeks(o, s)
        rows = {"Delta": g.delta, "Gamma": g.gamma, "Vega": g.vega, "Theta": g.theta, "Rho": g.rho}
    else:
        gs = [greeks(o.with_(spot=x), steps) for x in s]
        rows = {k: [getattr(g, k.lower()) for g in gs] for k in GREEK_HELP}
    return pd.DataFrame(rows, index=s)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_heatmap(o: OptionSpec, spots: tuple[float, ...], vols: tuple[float, ...]) -> np.ndarray:
    s = np.array(spots)
    if o.style == "european":
        return np.array([bs_price(o.with_(vol=v), s) for v in vols])
    return np.array([[binomial(o.with_(spot=x, vol=v), 120).price for x in s] for v in vols])


@st.cache_data(show_spinner=False, max_entries=16)
def cached_methods(o: OptionSpec, steps: int, n_paths: int):
    return compare_methods(o, steps, n_paths)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_convergence(o: OptionSpec) -> pd.DataFrame:
    ns = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 600, 800]
    return pd.DataFrame({"pas": ns, "prix": [binomial(o, n).price for n in ns]})


@st.cache_data(show_spinner=False, max_entries=16)
def cached_mc_convergence(o: OptionSpec) -> pd.DataFrame:
    ns = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000]
    res = [monte_carlo(o, n) for n in ns]
    return pd.DataFrame(
        {"tirages": ns, "prix": [r.price for r in res], "erreur": [r.std_error for r in res]}
    )


@st.cache_data(show_spinner="Récupération du cours et de la volatilité…", ttl=900)
def cached_underlying(ticker: str):
    return fetch_underlying(ticker)


# ----------------------------------------------------------------------------- mise en forme


def num(x: float, digits: int = 2, suffix: str = "") -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/d"
    return f"{x:,.{digits}f}".replace(",", " ") + suffix


def base_layout(fig: go.Figure, height: int = 420, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=1.1, x=0),
        **kw,
    )
    return fig


# ----------------------------------------------------------------------------- page

st.title("Pricer d'options")
st.caption(
    "Calcule le prix et les sensibilités d'une option sur action avec trois méthodes qui se "
    "vérifient entre elles : formule de Black-Scholes, arbre binomial et Monte-Carlo. Les options "
    "ne sont pas éligibles au PEA : c'est un outil pour comprendre et s'exercer."
)

with st.sidebar:
    st.header("Sous-jacent")
    source = st.radio("Source", ["Saisie manuelle", "Action (Yahoo Finance)"], horizontal=False)
    und = None
    if source == "Action (Yahoo Finance)":
        ticker = st.text_input("Ticker", value="MC.PA", help="Ex. MC.PA (LVMH), AI.PA, TTE.PA")
        if st.button("Récupérer le cours", type="primary"):
            st.session_state["pricer_ticker"] = ticker.strip().upper()
        tk = st.session_state.get("pricer_ticker")
        if tk:
            try:
                und = cached_underlying(tk)
            except ValueError as exc:
                st.error(str(exc))
        if und is not None:
            st.caption(
                f"{und.name}, cours du {und.as_of}. Volatilité historique sur 1 an et dividendes "
                "des 12 derniers mois pré-remplis ci-dessous."
            )

    default_spot = und.spot if und else 100.0
    spot = st.number_input(
        "Cours du sous-jacent",
        min_value=0.01,
        value=float(round(default_spot, 2)),
        step=1.0,
        key=f"spot_{und.ticker if und else 'm'}",
    )

    st.header("Option")
    kind_label = st.radio("Type", ["Call (droit d'acheter)", "Put (droit de vendre)"])
    style_label = st.radio(
        "Exercice",
        ["Européenne (à l'échéance)", "Américaine (à tout moment)"],
        help="Américaine : l'exercice anticipé peut valoir de l'argent, surtout pour un put.",
    )
    side = st.radio(
        "Position",
        ["Acheteur", "Vendeur"],
        horizontal=True,
        help="Le vendeur encaisse la prime et prend le risque inverse.",
    )
    strike = st.number_input(
        "Prix d'exercice",
        min_value=0.01,
        value=float(round(default_spot, 0)) or 100.0,
        step=1.0,
        key=f"strike_{und.ticker if und else 'm'}",
    )
    days = st.number_input(
        "Échéance (jours calendaires)", min_value=0, max_value=3650, value=182, step=1
    )
    vol_pct = st.number_input(
        "Volatilité (%)",
        min_value=0.1,
        max_value=300.0,
        value=float(round(und.hist_vol * 100, 1)) if und else 20.0,
        step=0.5,
        key=f"vol_{und.ticker if und else 'm'}",
    )
    rate_pct = st.number_input(
        "Taux sans risque (%)",
        min_value=-5.0,
        max_value=20.0,
        value=2.0,
        step=0.25,
        help="Taux d'intérêt continu sur la durée de l'option.",
    )
    div_pct = st.number_input(
        "Rendement du dividende (%)",
        min_value=0.0,
        max_value=30.0,
        value=float(round(und.div_yield * 100, 2)) if und else 0.0,
        step=0.25,
        key=f"div_{und.ticker if und else 'm'}",
    )

    st.header("Précision")
    steps = st.select_slider(
        "Pas de l'arbre binomial", [100, 200, 300, 500, 800, 1000, 2000], value=500
    )
    n_paths = st.select_slider(
        "Tirages Monte-Carlo",
        [10_000, 50_000, 100_000, 200_000, 500_000],
        value=100_000,
        format_func=lambda n: f"{n:,}".replace(",", " "),
    )

kind = "call" if kind_label.startswith("Call") else "put"
style = "european" if style_label.startswith("Européenne") else "american"
sign = 1.0 if side == "Acheteur" else -1.0
ccy = f" {und.currency}" if und and und.currency else ""

try:
    o = OptionSpec(
        spot, strike, days / 365, rate_pct / 100, vol_pct / 100, div_pct / 100, kind, style
    ).validate()
    premium, g = cached_price_and_greeks(o, steps)
except ValueError as exc:
    st.error(f"Paramètres invalides : {exc}")
    st.stop()

intr = float(intrinsic(o.spot, o.strike, o.kind))
time_value = premium - intr
breakeven = o.strike + premium if kind == "call" else o.strike - premium
moneyness = (
    "dans la monnaie"
    if intr > 0
    else "à la monnaie"
    if abs(o.spot - o.strike) < 1e-9
    else "hors de la monnaie"
)

action = "Achat" if sign > 0 else "Vente"
style_txt = "européen" if style == "european" else "américain"
st.markdown(
    f"**{action} d'un {kind} {style_txt}** de prix d'exercice {num(o.strike)}{ccy}, "
    f"échéance {days} jours, sur un sous-jacent à "
    f"{num(o.spot)}{ccy} : l'option est {moneyness}."
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric(
    "Prix de l'option",
    num(premium, 4) + ccy,
    help="Black-Scholes pour une européenne, arbre binomial pour une américaine.",
)
m2.metric(
    "Valeur intrinsèque", num(intr, 4) + ccy, help="Ce que rapporterait un exercice immédiat."
)
m3.metric(
    "Valeur temps",
    num(time_value, 4) + ccy,
    help="Prix moins valeur intrinsèque : ce qu'on paie pour le temps et la volatilité.",
)
m4.metric(
    "Probabilité d'exercice",
    f"{exercise_probability(o):.0%}",
    help="Probabilité risque-neutre (N(d2) pour un call), calculée comme pour une européenne. "
    "Ce n'est pas une prévision : elle suppose une croissance au taux sans risque.",
)
m5.metric(
    "Point mort à l'échéance",
    num(breakeven, 2) + ccy,
    help="Cours du sous-jacent à l'échéance où l'acheteur récupère exactement sa prime.",
)

st.subheader("Grecques" + (" (position vendeuse : signes inversés)" if sign < 0 else ""))
gs = g.scaled(sign)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Delta", num(gs.delta, 4), help=GREEK_HELP["Delta"])
c2.metric("Gamma", num(gs.gamma, 5), help=GREEK_HELP["Gamma"])
c3.metric("Vega", num(gs.vega, 4), help=GREEK_HELP["Vega"])
c4.metric("Theta (par jour)", num(gs.theta, 4), help=GREEK_HELP["Theta"])
c5.metric("Rho", num(gs.rho, 4), help=GREEK_HELP["Rho"])
if style == "american":
    st.caption(
        "Américaine : delta, gamma et theta tirés de l'arbre ; vega et rho par différences finies."
    )

with st.expander("Volatilité implicite : partir d'un prix de marché"):
    st.markdown(
        "Entre le prix auquel l'option se traite : le pricer cherche la volatilité qui le "
        "redonne. Comparée à la volatilité historique, elle dit si le marché anticipe plus ou "
        "moins d'agitation que par le passé."
    )
    mkt = st.number_input(
        "Prix de marché de l'option",
        min_value=0.0,
        value=float(round(premium, 2)),
        step=0.05,
        key="iv_price",
    )
    if days == 0:
        st.info("Pas de volatilité implicite à l'échéance.")
    elif mkt > 0:
        try:
            iv = implied_vol(mkt, o, steps=200)
            i1, i2 = st.columns(2)
            i1.metric("Volatilité implicite", f"{iv:.2%}")
            i2.metric("Écart avec la volatilité saisie", f"{(iv - o.vol) * 100:+.2f} pts")
        except ValueError as exc:
            st.warning(str(exc))

tabs = st.tabs(
    [
        "Profil de gain",
        "Grecques selon le cours",
        "Sensibilité à la volatilité",
        "Monte-Carlo",
        "Comparaison des méthodes",
        "Comment ça marche",
    ]
)

lo, hi = max(0.01, min(o.spot, o.strike) * 0.5), max(o.spot, o.strike) * 1.5
grid = tuple(np.round(np.linspace(lo, hi, 81), 6))

with tabs[0]:
    today = cached_curve_today(o, grid, min(steps, 200))
    at_exp = intrinsic(np.array(grid), o.strike, o.kind)
    pnl_today = sign * (today - premium)
    pnl_exp = sign * (at_exp - premium)
    fig = go.Figure()
    fig.add_scatter(x=grid, y=pnl_exp, name="À l'échéance", line=dict(color=PRUSSIAN, width=2.5))
    fig.add_scatter(
        x=grid,
        y=pnl_today,
        name="Aujourd'hui (valeur de l'option)",
        line=dict(color=CAUTION, width=2, dash="dash"),
    )
    fig.add_hline(y=0, line_color=RULE)
    fig.add_vline(
        x=o.strike,
        line_dash="dot",
        line_color=NEUTRAL,
        annotation_text="Prix d'exercice",
        annotation_font_color=INK_MUTED,
    )
    fig.add_vline(
        x=o.spot,
        line_color=NEUTRAL,
        annotation_text="Cours actuel",
        annotation_position="bottom right",
        annotation_font_color=INK_MUTED,
    )
    if lo < breakeven < hi:
        fig.add_scatter(
            x=[breakeven],
            y=[0],
            mode="markers",
            name="Point mort",
            marker=dict(color=PRUSSIAN, size=9, symbol="diamond"),
        )
    base_layout(
        fig,
        xaxis_title=f"Cours du sous-jacent{ccy}",
        yaxis_title=f"Gain ou perte {'de l' + chr(39) + 'acheteur' if sign > 0 else 'du vendeur'}",
    )
    st.plotly_chart(fig, width="stretch")
    worst = (
        "la prime payée"
        if sign > 0
        else ("illimitée" if kind == "call" else "le prix d'exercice moins la prime")
    )
    st.caption(
        f"Perte maximale : {worst}. "
        + (
            "Gain maximal : illimité."
            if sign > 0 and kind == "call"
            else f"Gain maximal : {num(o.strike - premium)}{ccy}."
            if sign > 0
            else f"Gain maximal : la prime encaissée ({num(premium)}{ccy})."
        )
    )

with tabs[1]:
    which = st.radio("Grecque", list(GREEK_HELP), horizontal=True, key="greek_pick")
    curves = cached_greek_curves(o, grid[::2], min(steps, 200))
    fig = go.Figure()
    fig.add_scatter(
        x=curves.index, y=sign * curves[which], name=which, line=dict(color=PRUSSIAN, width=2.5)
    )
    fig.add_vline(
        x=o.strike,
        line_dash="dot",
        line_color=NEUTRAL,
        annotation_text="Prix d'exercice",
        annotation_font_color=INK_MUTED,
    )
    fig.add_vline(
        x=o.spot,
        line_color=NEUTRAL,
        annotation_text="Cours actuel",
        annotation_position="bottom right",
        annotation_font_color=INK_MUTED,
    )
    base_layout(fig, xaxis_title=f"Cours du sous-jacent{ccy}", yaxis_title=which, showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(GREEK_HELP[which])

with tabs[2]:
    factors = [0.5, 1.0, 1.5, 2.0]
    vols = tuple(round(max(0.01, o.vol * f), 6) for f in factors)
    spots_h = tuple(np.round(np.linspace(lo, hi, 61 if style == "european" else 31), 6))
    with st.spinner("Calcul des courbes…"):
        z = cached_heatmap(o, spots_h, vols)
    fig = go.Figure()
    shades = ["#9DB7CF", "#1F4E79", "#A86A12", "#6B4C8A"]
    for v, row, color in zip(vols, z, shades):
        current = abs(v - o.vol) < 1e-9
        fig.add_scatter(
            x=spots_h,
            y=sign * row,
            name=f"Volatilité {v:.0%}" + (" (actuelle)" if current else ""),
            line=dict(color=color, width=3 if current else 1.8),
        )
    intrinsic_line = intrinsic(np.array(spots_h), o.strike, o.kind)
    fig.add_scatter(
        x=spots_h,
        y=sign * intrinsic_line,
        name="Valeur intrinsèque",
        line=dict(color=NEUTRAL, width=1, dash="dot"),
    )
    fig.add_vline(
        x=o.spot,
        line_color=NEUTRAL,
        annotation_text="Cours actuel",
        annotation_position="bottom right",
        annotation_font_color=INK_MUTED,
    )
    base_layout(
        fig,
        height=440,
        xaxis_title=f"Cours du sous-jacent{ccy}",
        yaxis_title=f"Valeur de la position{ccy}",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Valeur de l'option selon le cours, pour plusieurs niveaux de volatilité. L'écart entre "
        "les courbes est le vega : plus l'action est agitée, plus l'option vaut cher, surtout "
        "près du prix d'exercice. L'écart avec la ligne pointillée est la valeur temps."
    )

with tabs[3]:
    paths = sample_paths(o, n_paths=60, steps=120)
    t_axis = np.linspace(0, days, paths.shape[1])
    fig = go.Figure()
    final_itm = intrinsic(paths[:, -1], o.strike, o.kind) > 0
    for i, path in enumerate(paths):
        fig.add_scatter(
            x=t_axis,
            y=path,
            mode="lines",
            showlegend=False,
            hoverinfo="skip",
            line=dict(width=1, color=GAIN if final_itm[i] else "rgba(94,107,120,0.45)"),
        )
    fig.add_hline(
        y=o.strike,
        line_dash="dot",
        line_color=LOSS,
        annotation_text="Prix d'exercice",
        annotation_font_color=INK_MUTED,
    )
    base_layout(fig, xaxis_title="Jours", yaxis_title=f"Cours simulé{ccy}", showlegend=False)
    st.plotly_chart(fig, width="stretch")
    if style == "european":
        mc = monte_carlo(o, n_paths)
        n_txt = f"{n_paths:,}".replace(",", " ")
        st.markdown(
            f"Monte-Carlo sur {n_txt} tirages : **{num(mc.price, 4)}{ccy}**, intervalle de "
            f"confiance à 95 % [{num(mc.ci95[0], 4)} ; {num(mc.ci95[1], 4)}]. "
            f"Black-Scholes : {num(float(bs_price(o)), 4)}{ccy}."
        )
    st.caption(
        "60 trajectoires possibles du cours (mouvement brownien géométrique, dérive au taux sans "
        "risque). En vert, celles qui finissent dans la monnaie. Le prix Monte-Carlo est la "
        "moyenne actualisée des gains sur toutes les trajectoires."
    )

with tabs[4]:
    with st.spinner("Calcul des trois méthodes…"):
        rows = cached_methods(o, steps, n_paths)
    ref = premium
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Méthode": r.method,
                    "Prix": round(r.price, 5),
                    "Écart au prix retenu": f"{r.price - ref:+.5f}",
                    "Erreur type": (
                        f"± {r.std_error:.5f}"
                        if r.std_error is not None
                        else "exacte"
                        if r.method == "Black-Scholes" and style == "european"
                        else "—"
                    ),
                    "Temps de calcul": f"{r.millis:.1f} ms",
                    "Remarque": r.note,
                }
                for r in rows
            ]
        ).set_index("Méthode"),
        width="stretch",
    )
    if style == "european":
        gap = parity_gap(o)
        st.caption(
            f"Parité call-put vérifiée : C − P − (S e^(−qT) − K e^(−rT)) = {gap:.2e}. "
            "Un écart non nul signalerait une erreur de calcul."
        )
    else:
        eu = float(bs_price(o.with_(style="european")))
        st.caption(
            f"Prime d'exercice anticipé : {num(premium - eu, 4)}{ccy} "
            f"({(premium / eu - 1) if eu > 0 else 0:.1%} de plus que l'européenne équivalente)."
        )
    left, right = st.columns(2)
    conv = cached_convergence(o)
    fig = go.Figure()
    fig.add_scatter(
        x=conv["pas"],
        y=conv["prix"],
        name="Arbre binomial",
        mode="lines+markers",
        line=dict(color=PRUSSIAN),
    )
    if style == "european":
        fig.add_hline(
            y=float(bs_price(o)),
            line_dash="dash",
            line_color=CAUTION,
            annotation_text="Black-Scholes",
            annotation_font_color=INK_MUTED,
        )
    base_layout(
        fig,
        height=340,
        xaxis_title="Nombre de pas",
        yaxis_title=f"Prix{ccy}",
        xaxis_type="log",
        showlegend=False,
        title="Convergence de l'arbre",
    )
    left.plotly_chart(fig, width="stretch")
    if style == "european":
        mcc = cached_mc_convergence(o)
        fig = go.Figure()
        fig.add_scatter(
            x=mcc["tirages"],
            y=mcc["prix"] + 1.96 * mcc["erreur"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
        fig.add_scatter(
            x=mcc["tirages"],
            y=mcc["prix"] - 1.96 * mcc["erreur"],
            mode="lines",
            fill="tonexty",
            fillcolor=PRUSSIAN_BAND_LIGHT,
            line=dict(width=0),
            name="Intervalle de confiance à 95 %",
        )
        fig.add_scatter(
            x=mcc["tirages"],
            y=mcc["prix"],
            name="Monte-Carlo",
            mode="lines+markers",
            line=dict(color=PRUSSIAN),
        )
        fig.add_hline(
            y=float(bs_price(o)),
            line_dash="dash",
            line_color=CAUTION,
            annotation_text="Black-Scholes",
            annotation_font_color=INK_MUTED,
        )
        base_layout(
            fig,
            height=340,
            xaxis_title="Nombre de tirages",
            yaxis_title=f"Prix{ccy}",
            xaxis_type="log",
            showlegend=False,
            title="Convergence du Monte-Carlo (bande : intervalle à 95 %)",
        )
        right.plotly_chart(fig, width="stretch")
    else:
        right.caption(
            "Pour une américaine, Black-Scholes ne s'applique pas (pas d'exercice anticipé) : "
            "l'arbre binomial sert de référence, recoupé par le Monte-Carlo de Longstaff-Schwartz."
        )

with tabs[5]:
    st.markdown(
        """
Une **option** donne le droit, sans l'obligation, d'acheter (call) ou de vendre (put) un actif à un
prix fixé (le prix d'exercice) jusqu'à une date donnée. Son prix dépend du cours, du prix
d'exercice, du temps restant, des taux, des dividendes et surtout de la **volatilité** : plus
l'action bouge, plus l'option a de chances de rapporter.

**Black-Scholes-Merton** donne une formule exacte pour une option européenne, en supposant que le
cours suit un mouvement brownien géométrique à volatilité constante :
"""
    )
    st.latex(
        r"C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \quad P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)"
    )
    st.latex(
        r"d_1 = \frac{\ln(S/K) + (r - q + \sigma^2/2)T}{\sigma \sqrt{T}}, "
        r"\quad d_2 = d_1 - \sigma\sqrt{T}"
    )
    st.markdown(
        """
**L'arbre binomial** (Cox-Ross-Rubinstein) découpe le temps en petits pas où le cours monte ou
descend, puis remonte l'arbre depuis l'échéance. À chaque nœud, une option américaine vaut le
maximum entre la continuation et l'exercice immédiat : c'est ce qui permet de la valoriser.

**Le Monte-Carlo** simule des milliers de trajectoires et fait la moyenne actualisée des gains.
Deux techniques réduisent l'erreur : les variables antithétiques (chaque tirage a son opposé) et une
variable de contrôle (le cours final, dont on connaît l'espérance exacte). Pour l'américaine, la
méthode de Longstaff-Schwartz estime par régression quand il vaut mieux exercer.

**Limites** : volatilité et taux supposés constants, pas de sauts de cours, pas de frais. Sur les
marchés réels, la volatilité implicite varie selon le prix d'exercice (le « smile »).
"""
    )
