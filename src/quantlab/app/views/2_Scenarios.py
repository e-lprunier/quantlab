"""Page Streamlit : scénarios futurs (6 mois, 1 an, 5 ans). Pas des prédictions."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantlab.app.services import DEFAULT_PARAMS, PRESETS, get_prices, run_comparison
from quantlab.backtest.engine import BacktestConfig
from quantlab.scenarios import (
    HORIZONS,
    DriftMode,
    fan_percentiles,
    simulate_equity_paths,
    summarize_horizon,
    trim_warmup,
)

st.set_page_config(
    page_title="Scénarios · quantlab", page_icon=":material/ssid_chart:", layout="wide"
)

STRATEGIES = [
    "Équi-pondéré",
    "Moyennes mobiles",
    "Momentum 12-1",
    "Variance minimale",
    "Risk parity",
    "Max Sharpe",
]
MIN_HISTORY_DAYS = 252


@st.cache_data(show_spinner="Chargement des prix…")
def cached_prices(source, tickers, start, n_assets, n_days, seed) -> pd.DataFrame:
    return get_prices(source, list(tickers), start, None, n_assets, n_days, seed)


@st.cache_data(show_spinner="Backtests en cours…")
def cached_returns(prices: pd.DataFrame, names: tuple[str, ...]) -> tuple[dict, dict]:
    config = BacktestConfig(commission_bps=5.0, slippage_bps=2.0, rebalance="ME")
    selection = [{"name": n, "params": dict(DEFAULT_PARAMS[n])} for n in names]
    results, errors = run_comparison(prices, selection, config)
    return {n: trim_warmup(r.returns) for n, r in results.items()}, errors


@st.cache_data(show_spinner="Simulation des scénarios…")
def cached_scenarios(returns: pd.Series, n_paths: int, drift_value: str, seed: int) -> dict:
    """Ne garde que des résumés (les trajectoires brutes sont lourdes en mémoire)."""
    paths = simulate_equity_paths(
        returns, max(HORIZONS.values()), n_paths=n_paths, drift=DriftMode(drift_value), seed=seed
    )
    return {
        label: (summarize_horizon(paths, days), fan_percentiles(paths, days))
        for label, days in HORIZONS.items()
    }


def eur(x: float) -> str:
    return f"{x:,.0f} €".replace(",", " ")


def pct(x: float) -> str:
    return f"{x:+.0%}"


def fan_chart(fan: pd.DataFrame, capital: float) -> go.Figure:
    x = fan.index / 21  # jours ouvrés -> mois
    f = fan * capital
    fig = go.Figure()
    fig.add_scatter(x=x, y=f["p90"], line_width=0, showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=x,
        y=f["p10"],
        fill="tonexty",
        fillcolor="rgba(31,78,121,0.10)",
        line_width=0,
        name="80 % des scénarios (10e à 90e centile)",
    )
    fig.add_scatter(x=x, y=f["p75"], line_width=0, showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=x,
        y=f["p25"],
        fill="tonexty",
        fillcolor="rgba(31,78,121,0.22)",
        line_width=0,
        name="50 % des scénarios (25e à 75e centile)",
    )
    fig.add_scatter(x=x, y=f["p50"], line=dict(color="#1F4E79", width=2.5), name="Scénario médian")
    fig.add_hline(
        y=capital, line_dash="dot", line_color="#5E6B78", annotation_text="Mise de départ"
    )
    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Mois à partir de maintenant",
        yaxis_title="Valeur du portefeuille (€)",
        legend=dict(orientation="h", y=1.12),
    )
    return fig


# ----------------------------------------------------------------------------- page

st.title("Scénarios")
st.caption(
    "Des milliers d'avenirs possibles pour tes stratégies, à 6 mois, 1 an et 5 ans. "
    "**Ce ne sont pas des prédictions** : on suppose seulement que l'avenir ressemble au passé. "
    "Outil pédagogique, pas un conseil en investissement."
)

st.sidebar.header("1. Données")
source = st.sidebar.radio("Source", ["Simulé", "Yahoo Finance"], horizontal=True)
tickers: tuple[str, ...] = ()
n_assets, n_days, seed = 6, 1500, 42
start_str = "2015-01-01"
if source == "Simulé":
    n_assets = st.sidebar.slider("Nombre d'actifs", 3, 12, 6)
    years = st.sidebar.slider("Historique (années)", 3, 12, 6)
    n_days = years * 252
    seed = int(st.sidebar.number_input("Seed", value=42, step=1))
else:
    preset = st.sidebar.selectbox("Univers prédéfini", list(PRESETS))
    raw = st.sidebar.text_input(
        "Tickers (séparés par des virgules)", value=", ".join(PRESETS[preset]), key=f"sc_{preset}"
    )
    tickers = tuple(t.strip().upper() for t in raw.split(",") if t.strip())
    start_str = str(st.sidebar.date_input("Début", date(2015, 1, 1)))

st.sidebar.header("2. Stratégies")
chosen = st.sidebar.multiselect(
    "Stratégies à projeter", STRATEGIES, default=["Équi-pondéré", "Momentum 12-1", "Risk parity"]
)
st.sidebar.caption(
    "Paramètres par défaut, frais de 7 bps par opération, rebalancement mensuel. "
    "Pour régler une stratégie en détail, utilise la page principale."
)

st.sidebar.header("3. Simulation")
capital = st.sidebar.number_input("Capital de départ (€)", 100, 10_000_000, 10_000, 500)
drift_mode = st.sidebar.selectbox(
    "Rendement supposé",
    [m.value for m in DriftMode],
    help=(
        "Le rendement moyen passé est en partie dû à la chance. « Réduit de moitié » est plus "
        "prudent ; « nul » montre uniquement le risque, sans aucun gain moyen."
    ),
)
n_paths = st.sidebar.select_slider("Nombre de simulations", [1000, 2000, 3000, 5000], value=3000)

if not chosen:
    st.info("Choisis au moins une stratégie dans la barre latérale.")
    st.stop()

try:
    prices = cached_prices(source, tickers, start_str, n_assets, n_days, seed)
except Exception as exc:  # noqa: BLE001
    st.error(f"Impossible de charger les prix : {exc}")
    st.stop()

returns_by_name, errors = cached_returns(prices, tuple(chosen))
for name, message in errors.items():
    st.warning(f"**{name}** : {message}")

usable: dict[str, pd.Series] = {}
for name, r in returns_by_name.items():
    if len(r) < MIN_HISTORY_DAYS:
        st.warning(f"**{name}** : moins d'un an d'historique exploitable, scénarios non fiables.")
    else:
        usable[name] = r
if not usable:
    st.stop()

scenarios = {n: cached_scenarios(r, n_paths, drift_mode, seed) for n, r in usable.items()}
history_years = {n: len(r) / 252 for n, r in usable.items()}

st.caption(
    f"{prices.shape[1]} actifs · historique utilisé : "
    + " · ".join(f"{n} {y:.1f} an(s)" for n, y in history_years.items())
)

pick = st.selectbox("Stratégie à détailler", list(usable))
tabs = st.tabs(list(HORIZONS))
for tab, (label, days) in zip(tabs, HORIZONS.items()):
    with tab:
        summary, fan = scenarios[pick][label]
        if label == "5 ans" and history_years[pick] < 5:
            st.warning(
                f"Cette projection à 5 ans s'appuie sur seulement {history_years[pick]:.1f} an(s) "
                "d'historique : elle est à prendre avec beaucoup de prudence."
            )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Mauvais cas",
            eur(capital * (1 + summary.p10)),
            pct(summary.p10),
            help="10 % des scénarios font pire que ça.",
        )
        c2.metric("Scénario médian", eur(capital * (1 + summary.p50)), pct(summary.p50))
        c3.metric(
            "Bon cas",
            eur(capital * (1 + summary.p90)),
            pct(summary.p90),
            help="10 % des scénarios font mieux que ça.",
        )
        c4.metric(
            "Probabilité de perte",
            f"{summary.prob_loss:.0%}",
            help="Part des scénarios où tu finis sous ta mise de départ.",
        )
        st.caption(
            f"Probabilité de subir à un moment une baisse d'au moins 20 % : "
            f"{summary.prob_drawdown_20:.0%}."
        )
        st.plotly_chart(fan_chart(fan, capital), width="stretch")

        rows = []
        for name, by_h in scenarios.items():
            s = by_h[label][0]
            rows.append(
                {
                    "Stratégie": name,
                    "Mauvais cas": pct(s.p10),
                    "Médian": pct(s.p50),
                    "Bon cas": pct(s.p90),
                    "Proba de perte": f"{s.prob_loss:.0%}",
                    "Proba de baisse ≥ 20 %": f"{s.prob_drawdown_20:.0%}",
                }
            )
        st.subheader(f"Comparaison à {label}")
        st.dataframe(pd.DataFrame(rows).set_index("Stratégie"), width="stretch")

with st.expander("Comment sont calculés ces scénarios ?"):
    st.markdown(
        "- On prend les rendements quotidiens passés de la stratégie (frais inclus).\n"
        "- On les rebat au hasard **par blocs d'environ un mois** (bootstrap par blocs) : cela "
        "conserve une partie de la mémoire du marché, comme les périodes agitées qui durent.\n"
        f"- On fabrique {n_paths} avenirs de 5 ans ; les horizons de 6 mois et 1 an sont leurs "
        "premiers mois.\n"
        "- Limites : le futur peut être très différent du passé (crise, changement de régime), "
        "et plus l'historique est court, moins ces chiffres sont fiables."
    )
