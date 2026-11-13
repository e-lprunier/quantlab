"""Page Streamlit : les bonnes affaires du jour (PEA), toutes les méthodes de quantlab combinées."""

from __future__ import annotations

import html
import math
import threading
from datetime import datetime
from pathlib import Path

import streamlit as st

from quantlab.app.components import ZONE_ICON, piotroski_lines
from quantlab.deals import WEIGHTS, DealsResult, build_deals
from quantlab.deals.engine import PARIS
from quantlab.opportunities import UNIVERSES

st.set_page_config(
    page_title="Bonnes affaires · quantlab", page_icon=":material/verified:", layout="wide"
)

DEFAULT_UNIVERSE = "Tout (CAC 40 + zone euro + moyennes FR)"
PRECOMPUTED = Path(__file__).resolve().parents[4] / "data" / "deals" / "latest.json"
SIGNAL_ICON = {"Bon moment": "🟢 Bon moment", "Neutre": "🟡 Neutre", "Attendre": "🔴 Attendre"}


@st.cache_resource
def daily_store() -> tuple[dict, threading.Lock]:
    """Résultats partagés entre tous les visiteurs : un calcul par jour et par univers."""
    return {}, threading.Lock()


def today() -> str:
    return datetime.now(PARIS).date().isoformat()


def load_precomputed(universe: str) -> DealsResult | None:
    if universe != DEFAULT_UNIVERSE or not PRECOMPUTED.exists():
        return None
    try:
        res = DealsResult.from_json(PRECOMPUTED.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return res if res.date == today() else None


def get_deals(universe: str, force: bool = False) -> DealsResult:
    store, lock = daily_store()
    key = (today(), universe)
    if not force:
        if key in store:
            return store[key]
        pre = load_precomputed(universe)
        if pre is not None:
            store[key] = pre
            return pre
    with lock:
        if key in store and not force:
            return store[key]
        bar = st.progress(0.0, text="Analyse du jour en cours…")
        res = build_deals(UNIVERSES[universe], on_progress=lambda x, m: bar.progress(x, text=m))
        bar.empty()
        store[key] = res
        return res


def fmt(x, spec: str, suffix: str = "") -> str:
    return "n/d" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:{spec}}{suffix}"


def score_color(s: float) -> str:
    return "#1D7A4E" if s >= 70 else "#4C8B62" if s >= 60 else "#A86A12" if s >= 50 else "#5E6B78"


def logo_html(d) -> str:
    """Logo en image de fond : s'il ne charge pas, la case reste simplement vide."""
    box = (
        "width:56px;height:56px;border-radius:12px;border:1px solid #CBD3CC;"
        "display:flex;align-items:center;justify-content:center;font-weight:700;"
    )
    if not d.logo_url:
        initials = html.escape("".join(w[0] for w in d.name.split()[:2]).upper() or d.ticker[:2])
        return f"<div style='{box}background:#E8ECE8;color:#1F4E79'>{initials}</div>"
    url = html.escape(d.logo_url, quote=True)
    return f"<div style='{box}background:white url(\"{url}\") center/40px no-repeat'></div>"


def deal_card(d) -> None:
    ccy = d.currency
    with st.container(border=True):
        c_logo, c_name, c_price, c_target, c_score = st.columns([0.7, 3, 1.4, 2, 1.2])
        c_logo.markdown(logo_html(d), unsafe_allow_html=True)
        with c_name:
            st.markdown(f"#### {d.name}")
            badge = "🟢 Opportunité" if d.category == "OPPORTUNITÉ" else "🟠 À surveiller"
            st.caption(
                f"`{d.ticker}` · {d.sector or 'secteur n/d'} · {badge} · "
                f"{SIGNAL_ICON.get(d.signal, d.signal)}"
            )
        c_price.metric("Cours", fmt(d.price, ",.2f", f" {ccy}"))
        c_price.caption(f"Prix d'achat max : **{fmt(d.buy_price, ',.2f', f' {ccy}')}**")
        if not math.isnan(d.target_1y):
            c_target.metric(
                "Prix médian des scénarios à 1 an",
                fmt(d.target_1y, ",.2f", f" {ccy}"),
                fmt(d.target_1y / d.price - 1, "+.0%"),
                help="Médiane de 2 000 scénarios simulés, rendement passé réduit de moitié par "
                "prudence. Ce n'est pas une certitude.",
            )
            c_target.caption(
                f"80 % des scénarios entre {fmt(d.target_1y_low, ',.2f')} et "
                f"{fmt(d.target_1y_high, ',.2f')} {ccy} · vraie valeur Buffett "
                f"{fmt(d.intrinsic_value, ',.2f', f' {ccy}')}"
            )
        else:
            c_target.metric("Vraie valeur Buffett", fmt(d.intrinsic_value, ",.2f", f" {ccy}"))
        c_score.markdown(
            f"<div style='text-align:center;border-radius:12px;padding:10px;color:white;"
            f"background:{score_color(d.score)}'><div style='font-size:12px'>Score</div>"
            f"<div style='font-size:30px;font-weight:700'>{d.score:.0f}</div>"
            "<div style='font-size:11px'>/100</div></div>",
            unsafe_allow_html=True,
        )

        why, watch = st.columns(2)
        with why:
            st.markdown("**✅ Pourquoi maintenant**")
            st.markdown("\n".join(f"- {r}" for r in d.reasons) or "-")
        with watch:
            st.markdown("**⚠️ Points de vigilance**")
            st.markdown("\n".join(f"- {r}" for r in d.risks) or "- Rien de particulier relevé.")

        with st.expander("Détails : score, risques, backtest, actualités"):
            s1, s2, s3 = st.columns(3)
            with s1:
                st.markdown("**Composition du score**")
                for k, v in d.components.items():
                    st.progress(min(v / 100, 1.0), text=f"{k} ({WEIGHTS[k]:.0%}) : {v:.0f}/100")
            with s2:
                st.markdown("**Risque et qualité**")
                st.markdown(
                    f"- Volatilité : {fmt(d.volatility, '.0%')} par an\n"
                    f"- Pire baisse (5 ans) : {fmt(d.max_drawdown, '.0%')}\n"
                    f"- Bêta vs Euro Stoxx 50 : {fmt(d.beta, '.2f')}\n"
                    f"- Sharpe (3 ans) : {fmt(d.sharpe_3y, '.2f')}\n"
                    f"- Rendement du cash (FCF / capitalisation) : {fmt(d.fcf_yield, '.1%')}\n"
                    f"- Rentabilité des capitaux propres : {fmt(d.roe, '.0%')}\n"
                    f"- Probabilité de gain à 1 an : {fmt(d.prob_gain_1y, '.0%')} · "
                    f"RSI : {fmt(d.rsi, '.0f')}"
                )
            with s3:
                st.markdown("**Backtest : suivre la tendance vs garder**")
                bt = d.backtest
                if bt:
                    st.markdown(
                        f"Sur {bt['years']:.1f} ans :\n"
                        f"- Garder l'action : {bt['hold_return']:+.0%} "
                        f"(pire baisse {bt['hold_max_drawdown']:.0%})\n"
                        f"- Suivre la tendance (MM 50/200) : {bt['trend_return']:+.0%} "
                        f"(pire baisse {bt['trend_max_drawdown']:.0%})"
                    )
                else:
                    st.caption("Historique trop court.")
                st.markdown("**Tests Buffett**")
                st.markdown("\n".join(f"- {t['name']} : {t['status']}" for t in d.tests))
            if d.piotroski_criteria or d.altman_zone != "n/d":
                q1, q2 = st.columns(2)
                with q1:
                    p = "n/d" if d.piotroski is None else f"{d.piotroski}/9"
                    st.markdown(f"**Santé financière : Piotroski {p}**")
                    st.markdown(piotroski_lines(d.piotroski_criteria))
                with q2:
                    z = "n/d" if math.isnan(d.altman_z) else f"{d.altman_z:.2f}"
                    st.markdown(
                        f"**Risque de faillite : Altman {z}** "
                        f"({ZONE_ICON.get(d.altman_zone, '⚪')} zone {d.altman_zone.lower()})"
                    )
                    st.caption(
                        "> 2,99 zone sûre · 1,81 à 2,99 zone grise · < 1,81 zone de détresse. "
                        "Indicatif : peu adapté aux services aux collectivités, BTP, télécoms et "
                        "distributeurs."
                    )
            if d.headlines:
                st.markdown("**Actualités des 7 derniers jours**")
                tone = {1: "🟢", 0: "⚪", -1: "🔴"}
                for h in d.headlines:
                    src = f" · {h['source']}" if h.get("source") else ""
                    st.markdown(f"{tone.get(h['tone'], '⚪')} [{h['title']}]({h['link']}){src}")
            elif d.news_available:
                st.caption("Aucune actualité trouvée cette semaine.")


# ----------------------------------------------------------------------------- page

st.title("Bonnes affaires du jour")
st.caption(
    "Chaque jour, quantlab passe au crible les actions éligibles au PEA avec toutes ses méthodes : "
    "méthode Buffett, analyse technique, scénarios simulés, backtest, risque et "
    "actualités Google News. **Ce sont des pistes à étudier, pas des conseils en investissement.**"
)

with st.sidebar:
    st.header("Réglages")
    universe = st.selectbox(
        "Univers (éligible PEA)", list(UNIVERSES), index=list(UNIVERSES).index(DEFAULT_UNIVERSE)
    )
    threshold = st.slider("Score minimum", 40, 90, 60, 5)
    include_watch = st.checkbox(
        "Inclure « à surveiller »",
        value=True,
        help="Actions solides sous leur vraie valeur, mais pas encore sous le prix d'achat max.",
    )
    force = st.button("Recalculer maintenant", help="Relance l'analyse complète (1 à 3 min).")

result = get_deals(universe, force=force)
deals = [
    d
    for d in result.deals
    if d.score >= threshold and (include_watch or d.category == "OPPORTUNITÉ")
]

generated = datetime.fromisoformat(result.generated_at)
st.caption(
    f"Analyse du {generated:%d/%m/%Y à %H:%M} · {result.analysed} actions analysées sur "
    f"{result.universe_size} · {len(result.deals)} passent les tests Buffett sous leur valeur."
)
c = result.category_counts
m1, m2, m3, m4 = st.columns(4)
m1.metric("Bonnes affaires (score ≥ seuil)", len(deals))
m2.metric("🟢 Opportunités", c.get("OPPORTUNITÉ", 0))
m3.metric("🟠 À surveiller", c.get("À SURVEILLER", 0))
m4.metric("🔵 Trop chères / 🔴 écartées", c.get("TROP CHÈRE", 0) + c.get("ÉCARTÉE", 0))

if deals:
    for d in deals:
        deal_card(d)
else:
    st.info(
        f"Aucune action n'atteint {threshold}/100 aujourd'hui. C'est normal quand le marché est "
        "cher : la méthode préfère ne rien proposer plutôt que forcer. Voici les plus proches."
    )
    for d in result.deals[:3]:
        deal_card(d)

if result.errors:
    with st.expander(f"⚠️ Données indisponibles ({len(result.errors)})"):
        for t, e in result.errors.items():
            st.caption(f"**{t}** : {e}")

with st.expander("Comment est calculé le score ?"):
    st.markdown(
        f"""
1. **Filtre Buffett** : seules les entreprises qui passent les 3 tests (bénéfices, cash, dette)
   et se paient sous leur vraie valeur estimée sont gardées (et Piotroski supérieur à 2/9).
   Prix d'achat max = vraie valeur moins 30 % de marge de sécurité.
2. **Score /100** = {WEIGHTS["Buffett"]:.0%} Buffett + {WEIGHTS["Qualité"]:.0%} qualité +
   {WEIGHTS["Technique"]:.0%} technique + {WEIGHTS["Scénarios"]:.0%} scénarios +
   {WEIGHTS["Actualités"]:.0%} actualités.
   - *Qualité* : score de Piotroski (9 critères : la santé financière s'améliore-t-elle ?).
     Un Piotroski de 2/9 ou moins écarte l'action. Le score d'Altman (risque de faillite) est
     affiché à titre indicatif : peu adapté à beaucoup de secteurs européens, il n'alerte que
     s'il confirme un Piotroski faible.
   - *Technique* : tendance (moyennes 50/200 j, momentum 12-1), MACD, RSI, Bollinger,
     stochastique, volume (voir la page Opportunités).
   - *Scénarios* : 2 000 avenirs simulés à partir des 5 dernières années de l'action (bootstrap par
     blocs, rendement passé réduit de moitié) ; probabilité de gain à 1 an et risque de baisse
     de 20 %. Le « prix médian à 1 an » en est la médiane : une fourchette, pas une promesse.
   - *Actualités* : ton des titres Google News des 7 derniers jours (lexique simple), pour les 15
     meilleures candidates.
3. **Backtest et risques** (affichés, non notés) : suivre la tendance vs garder l'action,
   volatilité, pire baisse, bêta, Sharpe, rendement du cash, rentabilité des capitaux propres.

Mise à jour automatique chaque matin de semaine ; sinon l'analyse se lance à la première visite
du jour (1 à 3 minutes) et reste en mémoire pour la journée.
"""
    )
st.caption(
    "Les marchés peuvent évoluer très différemment des scénarios. Vérifie toujours une entreprise "
    "(page « Méthode Buffett ») et l'éligibilité PEA auprès de ton courtier avant d'acheter."
)
