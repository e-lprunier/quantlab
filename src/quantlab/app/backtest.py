"""Onglet « Backtest » : comparaison de stratégies et optimisation de portefeuille."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from quantlab.app.services import (
    DEFAULT_PARAMS,
    PRESETS,
    STRATEGY_NAMES,
    format_metrics,
    frontier_data,
    get_prices,
    metrics_table,
    run_comparison,
)
from quantlab.backtest.engine import BacktestConfig
from quantlab.metrics.performance import drawdown_series

st.set_page_config(page_title="quantlab", page_icon=":material/query_stats:", layout="wide")

REBALANCE_OPTIONS = {"Mensuel": "ME", "Hebdomadaire": "W", "Quotidien": None}


# ----------------------------------------------------------------------------- cache


@st.cache_data(show_spinner="Chargement des prix…")
def cached_prices(source, tickers, start, end, n_assets, n_days, seed) -> pd.DataFrame:
    return get_prices(source, list(tickers), start, end, n_assets, n_days, seed)


@st.cache_data(show_spinner="Backtests en cours…")
def cached_comparison(prices, selection_json, config_json, value_scores):
    selection = json.loads(selection_json)
    config = BacktestConfig(**json.loads(config_json))
    return run_comparison(prices, selection, config, value_scores)


# ----------------------------------------------------------------------------- sidebar

st.sidebar.title("Réglages")

st.sidebar.header("1. Univers et données")
source = st.sidebar.radio("Source", ["Simulé", "Yahoo Finance"], horizontal=True)

tickers: tuple[str, ...] = ()
n_assets, n_days, seed = 6, 1500, 42
end_str: str | None = None
if source == "Simulé":
    n_assets = st.sidebar.slider("Nombre d'actifs", 3, 12, 6)
    years = st.sidebar.slider("Historique (années)", 3, 12, 6)
    n_days = years * 252
    seed = st.sidebar.number_input("Seed", value=42, step=1)
    start_str = "2015-01-01"
else:
    preset = st.sidebar.selectbox("Univers prédéfini", list(PRESETS))
    raw = st.sidebar.text_input(
        "Tickers (séparés par des virgules)",
        value=", ".join(PRESETS[preset]),
        key=f"tickers_{preset}",
    )
    tickers = tuple(t.strip().upper() for t in raw.split(",") if t.strip())
    start_str = str(st.sidebar.date_input("Début", date(2015, 1, 1)))
    end_str = str(st.sidebar.date_input("Fin", date.today()))

try:
    prices = cached_prices(source, tickers, start_str, end_str, n_assets, n_days, int(seed))
except Exception as exc:  # noqa: BLE001
    st.error(f"Impossible de charger les prix : {exc}")
    st.info(
        "Yahoo Finance nécessite un accès réseau et l'extra `data` "
        "(`pip install -e '.[data]'`). Le mode « Simulé » fonctionne hors-ligne."
    )
    st.stop()

st.sidebar.header("2. Exécution")
commission = st.sidebar.number_input("Commission (bps)", 0.0, 100.0, 5.0, 0.5)
slippage = st.sidebar.number_input("Slippage (bps)", 0.0, 100.0, 2.0, 0.5)
rebalance_label = st.sidebar.selectbox("Rebalancement", list(REBALANCE_OPTIONS))
risk_free = st.sidebar.number_input("Taux sans risque annuel (%)", 0.0, 10.0, 0.0, 0.25) / 100

st.sidebar.header("3. Stratégies")
chosen = st.sidebar.multiselect(
    "Stratégies à comparer",
    STRATEGY_NAMES,
    default=["Équi-pondéré", "Moyennes mobiles", "Momentum 12-1", "Risk parity"],
)

selection: list[dict] = []
value_scores = None
for name in chosen:
    params = dict(DEFAULT_PARAMS[name])
    with st.sidebar.expander(f"Paramètres : {name}"):
        if name == "Moyennes mobiles":
            params["fast"] = st.number_input("MM courte", 2, 250, 50, key=f"{name}_fast")
            params["slow"] = st.number_input("MM longue", 5, 500, 200, key=f"{name}_slow")
        elif name == "Momentum 12-1":
            params["lookback"] = st.number_input("Fenêtre (jours)", 40, 500, 252, key=f"{name}_lb")
            params["skip"] = st.number_input("Jours ignorés", 0, 60, 21, key=f"{name}_skip")
            params["quantile"] = st.slider("Part d'actifs achetés", 0.1, 1.0, 0.3, key=f"{name}_q")
        elif name in ("Variance minimale", "Risk parity", "Max Sharpe", "Black-Litterman"):
            params["lookback"] = st.number_input("Fenêtre (jours)", 60, 750, 252, key=f"{name}_lb")
            params["step"] = st.number_input(
                "Ré-optimisation (jours)", 5, 126, 21, key=f"{name}_st"
            )
            if name != "Risk parity":
                cap = st.slider("Poids max par actif (%)", 10, 100, 100, 5, key=f"{name}_cap")
                params["max_weight"] = None if cap == 100 else cap / 100
            if name == "Black-Litterman":
                params["tau"] = st.number_input("τ (incertitude du prior)", 0.01, 0.5, 0.05, 0.01)
                params["risk_aversion"] = st.number_input(
                    "Aversion au risque δ", 0.5, 10.0, 2.5, 0.5
                )
                st.caption("Vues absolues (rendement annualisé). Marché supposé équi-pondéré.")
                views_df = st.data_editor(
                    pd.DataFrame(
                        {
                            "asset": pd.Series(dtype="object"),
                            "q (%)": pd.Series(dtype="float"),
                            "confidence": pd.Series(dtype="float"),
                        }
                    ),
                    num_rows="dynamic",
                    column_config={
                        "asset": st.column_config.SelectboxColumn(
                            "Actif", options=list(prices.columns), required=True
                        ),
                        "q (%)": st.column_config.NumberColumn("Rendement (%)", step=0.5),
                        "confidence": st.column_config.NumberColumn(
                            "Confiance (0-1]", min_value=0.01, max_value=1.0, step=0.05
                        ),
                    },
                    key="bl_views",
                )
                params["views"] = [
                    {"asset": r["asset"], "q": r["q (%)"] / 100, "confidence": r["confidence"]}
                    for _, r in views_df.dropna().iterrows()
                ]
                st.warning(
                    "Des vues fixes sur tout l'historique supposent que tu connaissais l'avenir : "
                    "ce n'est qu'une démonstration."
                )
        elif name == "Value (CSV)":
            params["publication_lag"] = st.number_input("Délai de publication (jours)", 0, 252, 63)
            params["quantile"] = st.slider("Part d'actifs achetés", 0.1, 1.0, 0.3, key="value_q")
            upload = st.file_uploader(
                "Scores value (CSV : date en 1re colonne, un ticker par colonne)"
            )
            if upload is not None:
                value_scores = pd.read_csv(upload, index_col=0, parse_dates=True)
    selection.append({"name": name, "params": params})

# ----------------------------------------------------------------------------- main

st.title("Backtest et optimisation de portefeuille")
st.caption(
    f"{prices.shape[1]} actifs · {prices.index[0]:%d/%m/%Y} → {prices.index[-1]:%d/%m/%Y} · "
    "Résultats passés ≠ résultats futurs. Attention au biais de survie sur les univers réels."
)

if not selection:
    st.info("Choisis au moins une stratégie dans la barre latérale.")
    st.stop()

config = BacktestConfig(
    commission_bps=commission,
    slippage_bps=slippage,
    rebalance=REBALANCE_OPTIONS[rebalance_label],
    risk_free_rate=risk_free,
)
config_json = json.dumps(
    {
        "commission_bps": config.commission_bps,
        "slippage_bps": config.slippage_bps,
        "rebalance": config.rebalance,
        "risk_free_rate": config.risk_free_rate,
    }
)
results, errors = cached_comparison(prices, json.dumps(selection), config_json, value_scores)
for name, message in errors.items():
    st.warning(f"**{name}** : {message}")
if not results:
    st.stop()

tab_perf, tab_risk, tab_weights, tab_frontier, tab_data = st.tabs(
    ["Performance", "Risque", "Poids", "Frontière efficiente", "Données"]
)

with tab_perf:
    log_scale = st.toggle("Échelle logarithmique", value=False)
    equity = pd.DataFrame({n: r.equity for n, r in results.items()})
    fig = px.line(equity, labels={"value": "Valeur (base 1)", "index": "", "variable": ""})
    if log_scale:
        fig.update_yaxes(type="log")
    st.plotly_chart(fig, width="stretch")

    table = metrics_table(results)
    st.dataframe(format_metrics(table), width="stretch")
    st.download_button("Télécharger les métriques (CSV)", table.to_csv(), "metrics.csv", "text/csv")

with tab_risk:
    dd = pd.DataFrame({n: drawdown_series(r.returns) for n, r in results.items()})
    fig = px.line(dd, labels={"value": "Drawdown", "index": "", "variable": ""})
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

    cost_total = pd.Series({n: r.costs.sum() for n, r in results.items()}, name="Coûts cumulés")
    st.caption("Coûts de transaction cumulés (somme des fractions du capital prélevées)")
    st.bar_chart(cost_total)

with tab_weights:
    pick = st.selectbox("Stratégie", list(results))
    weights = results[pick].weights.resample("ME").last()
    fig = px.area(weights, labels={"value": "Poids", "index": "", "variable": ""})
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

with tab_frontier:
    try:
        fd = frontier_data(prices)
        fig = go.Figure()
        fig.add_scatter(
            x=fd["frontier"]["volatility"],
            y=fd["frontier"]["return"],
            mode="lines",
            name="Frontière efficiente",
        )
        fig.add_scatter(
            x=fd["assets"]["volatility"],
            y=fd["assets"]["return"],
            mode="markers+text",
            text=fd["assets"].index,
            textposition="top center",
            name="Actifs",
        )
        for label, pt in fd["special"].items():
            fig.add_scatter(
                x=[pt["volatility"]],
                y=[pt["return"]],
                mode="markers",
                name=label,
                marker={"size": 12, "symbol": "diamond"},
            )
        fig.update_layout(xaxis_title="Volatilité annualisée", yaxis_title="Rendement annualisé")
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Estimée sur tout l'échantillon (in-sample) avec covariance Ledoit-Wolf.")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Frontière indisponible : {exc}")

with tab_data:
    st.subheader("Prix (base 100)")
    st.plotly_chart(px.line(prices / prices.iloc[0] * 100), width="stretch")
    st.subheader("Corrélations des rendements")
    corr = prices.pct_change().dropna().corr()
    st.plotly_chart(
        px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f"),
        width="stretch",
    )
    st.dataframe(prices.tail(10), width="stretch")
