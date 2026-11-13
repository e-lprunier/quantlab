"""Éléments d'interface partagés entre les onglets."""

from __future__ import annotations

import math

import streamlit as st

from quantlab.quality import QualityReport

ZONE_ICON = {"Sûre": "🟢", "Grise": "🟠", "Détresse": "🔴", "n/d": "⚪"}
CRIT_ICON = {True: "✅", False: "❌", None: "⚪"}


def piotroski_lines(criteria) -> str:
    """Liste markdown des 9 critères (objets Criterion ou dicts)."""
    out = []
    for c in criteria:
        get = c.get if isinstance(c, dict) else lambda k, c=c: getattr(c, k)
        detail = f" · {get('detail')}" if get("detail") and get("detail") != "n/d" else ""
        out.append(f"- {CRIT_ICON[get('passed')]} {get('name')}{detail}")
    return "\n".join(out)


def render_quality(q: QualityReport) -> None:
    """Section « Santé financière » : Piotroski + Altman."""
    st.subheader("Santé financière")
    p, z = q.piotroski, q.altman
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.metric(
            "Score de Piotroski",
            "n/d" if p.score is None else f"{p.score}/9",
            help="9 critères : rentabilité, structure financière, efficacité, comparés à l'année "
            "précédente. 8-9 excellente, 6-7 bonne, 4-5 moyenne, 0-3 faible.",
        )
        st.caption(f"{p.label} · {p.points} critère(s) rempli(s) sur {p.available} calculables")
        st.markdown(piotroski_lines(p.criteria))
    with c2, st.container(border=True):
        st.metric(
            "Score d'Altman (risque de faillite)",
            "n/d" if math.isnan(z.z) else f"{z.z:.2f}",
            help="> 2,99 zone sûre · 1,81 à 2,99 zone grise · < 1,81 zone de détresse. "
            "Conçu pour l'industrie : souvent bas pour les services aux collectivités, le BTP, "
            "les télécoms et les distributeurs sans que ce soit alarmant. Affiché à titre "
            "indicatif, il ne compte pas dans les scores.",
        )
        st.caption(
            f"{ZONE_ICON[z.zone]} Zone {z.zone.lower()}"
            + (" · calcul partiel" if z.partial else "")
        )
        for name, v in z.components.items():
            st.markdown(f"- {name} : {v:.2f}")
        if z.partial:
            st.caption("Un poste manquait chez Yahoo Finance et a été compté à 0.")
        if q.altman_alert:
            st.warning("Zone de détresse confirmée par un Piotroski faible : risque à vérifier.")
        elif z.zone == "Détresse":
            st.caption(
                "Zone de détresse mais Piotroski correct : souvent un effet du secteur "
                "(beaucoup d'actifs et de dettes), pas forcément un danger."
            )
