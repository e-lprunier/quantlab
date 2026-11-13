"""Charte graphique de quantlab : couleurs, graphiques Plotly et petites retouches CSS.

Les couleurs de base de l'interface sont dans `.streamlit/config.toml` ; ce module les reprend
pour les graphiques et les éléments dessinés à la main. Voir DESIGN.md.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PAPER = "#F4F6F4"
PAPER_DARK = "#E8ECE8"
INK = "#16243A"
INK_MUTED = "#55606E"
PRUSSIAN = "#1F4E79"
RULE = "#CBD3CC"
GAIN = "#1D7A4E"
LOSS = "#B3261E"
CAUTION = "#A86A12"
NEUTRAL = "#5E6B78"

CATEGORICAL = [PRUSSIAN, CAUTION, GAIN, "#6B4C8A", LOSS, NEUTRAL, "#3E8EB5", "#8C7A3D"]
PRUSSIAN_BAND_LIGHT = "rgba(31,78,121,0.10)"
PRUSSIAN_BAND = "rgba(31,78,121,0.22)"

CSS = f"""
<style>
/* Chiffres alignés en colonnes partout */
html, body, [data-testid="stAppViewContainer"] {{ font-variant-numeric: tabular-nums; }}
/* Titre de page : la seule audace typographique */
[data-testid="stAppViewContainer"] h1 {{
  letter-spacing: -0.02em; line-height: 1.05; padding-bottom: 0.35rem;
}}
[data-testid="stMainBlockContainer"] {{ max-width: 1320px; padding-top: 2.6rem; }}
/* Métriques : libellé discret, valeur nette */
[data-testid="stMetricLabel"] p {{ color: {INK_MUTED}; font-size: 0.85rem; }}
[data-testid="stMetricValue"] {{ letter-spacing: -0.01em; }}
/* Légendes en encre atténuée, lignes courtes */
[data-testid="stCaptionContainer"] p {{ color: {INK_MUTED}; max-width: 80ch; }}
/* Cartes : filet fin, pas d'ombre */
[data-testid="stVerticalBlockBorderWrapper"] {{ box-shadow: none; }}
/* Navigation : onglet actif souligné à l'encre */
[data-testid="stSidebarNav"] a[aria-current="page"] {{
  box-shadow: inset 3px 0 0 {PRUSSIAN};
}}
</style>
"""


def plotly_template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=CATEGORICAL,
        xaxis=dict(gridcolor="#DDE3DE", linecolor=RULE, zerolinecolor=RULE, ticks=""),
        yaxis=dict(gridcolor="#DDE3DE", linecolor=RULE, zerolinecolor=RULE, ticks=""),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK_MUTED)),
        hoverlabel=dict(bgcolor="white", bordercolor=RULE, font=dict(color=INK)),
        title=dict(font=dict(family="Newsreader, serif", size=18, color=INK)),
    )
    return t


def apply_theme() -> None:
    """À appeler une fois par exécution (dans le point d'entrée de l'app)."""
    pio.templates["quantlab"] = plotly_template()
    pio.templates.default = "plotly_white+quantlab"
    st.html(CSS)
