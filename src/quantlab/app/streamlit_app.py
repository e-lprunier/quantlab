"""Point d'entrée de l'app : `streamlit run src/quantlab/app/streamlit_app.py`.

Déclare les onglets et leurs noms (les fichiers sont dans `views/` et `backtest.py`).
"""

from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
VIEWS = HERE / "views"

navigation = st.navigation(
    [
        st.Page(
            HERE / "backtest.py", title="Backtest", icon="📈", url_path="backtest", default=True
        ),
        st.Page(
            VIEWS / "1_Methode_Buffett.py", title="Méthode Buffett", icon="🧮", url_path="buffett"
        ),
        st.Page(VIEWS / "2_Scenarios.py", title="Scénarios", icon="🔮", url_path="scenarios"),
        st.Page(
            VIEWS / "3_Opportunites.py", title="Opportunités", icon="🎯", url_path="opportunites"
        ),
        st.Page(
            VIEWS / "4_Bonnes_affaires.py",
            title="quantlab tool",
            icon="💎",
            url_path="quantlab-tool",
        ),
    ]
)
navigation.run()
