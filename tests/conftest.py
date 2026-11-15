"""Réglages communs aux tests."""

import pytest


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    """Vide les caches Streamlit entre deux tests.

    `st.cache_data` survit d'un test à l'autre dans le même processus : sans ça, une recherche
    ou un appel simulé dans un test renvoie sa valeur en cache au test suivant.
    """
    try:
        import streamlit as st
    except ImportError:  # pragma: no cover - streamlit absent
        yield
        return
    st.cache_data.clear()
    yield
    st.cache_data.clear()
