"""Point d'entrée de l'app : `streamlit run src/quantlab/app/streamlit_app.py`.

Déclare les onglets et leurs noms (les fichiers sont dans `views/` et `backtest.py`),
puis applique la charte graphique (voir DESIGN.md).
"""

from pathlib import Path

import streamlit as st

from quantlab.app.theme import apply_theme

HERE = Path(__file__).parent
VIEWS = HERE / "views"

st.set_page_config(page_title="quantlab", page_icon=":material/monitoring:", layout="wide")
apply_theme()

navigation = st.navigation(
    [
        st.Page(
            HERE / "backtest.py",
            title="Backtest",
            icon=":material/query_stats:",
            default=True,
        ),
        st.Page(
            VIEWS / "1_Methode_Buffett.py",
            title="Méthode Buffett",
            icon=":material/account_balance:",
            url_path="buffett",
        ),
        st.Page(
            VIEWS / "2_Scenarios.py",
            title="Scénarios",
            icon=":material/ssid_chart:",
            url_path="scenarios",
        ),
        st.Page(
            VIEWS / "3_Opportunites.py",
            title="Opportunités",
            icon=":material/radar:",
            url_path="opportunites",
        ),
        st.Page(
            VIEWS / "5_Pricer.py",
            title="Pricer d'options",
            icon=":material/functions:",
            url_path="pricer",
        ),
        st.Page(
            VIEWS / "6_MA.py",
            title="M&A",
            icon=":material/handshake:",
            url_path="ma",
        ),
        st.Page(
            VIEWS / "4_Bonnes_affaires.py",
            title="quantlab tool",
            icon=":material/verified:",
            url_path="quantlab-tool",
        ),
    ]
)
navigation.run()
