"""Les commandes du pont : une fonction par écran de l'application.

Chaque commande reçoit un dictionnaire d'arguments déjà décodé et renvoie une structure
que ``jsonable`` sait convertir. Les erreurs attendues (ticker introuvable, réseau absent)
sont levées en ``BridgeError`` avec un message lisible ; le reste est rattrapé par
``dispatch``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

from quantlab.bridge.protocol import (
    BridgeError,
    command,
    get_bool,
    get_choice,
    get_float,
    get_int,
    need_str,
    progress,
)

DEALS_RELATIVE = Path("data") / "deals" / "latest.json"
HISTORY_RELATIVE = Path("data") / "deals" / "history"


def repo_root(args: dict | None = None) -> Path:
    """Racine du dépôt quantlab.

    L'application passe le chemin qu'elle connaît ; sinon on remonte depuis le paquet,
    ce qui fonctionne pour une installation en mode editable (``pip install -e .``).
    """
    if args:
        given = args.get("root")
        if isinstance(given, str) and given.strip():
            return Path(given).expanduser()
    import quantlab

    return Path(quantlab.__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- diagnostic


@command("health")
def health(args: dict) -> dict:
    """Ce dont l'application a besoin pour savoir si elle peut travailler.

    Ne lève jamais sur une bibliothèque absente : l'intérêt de cette commande est
    justement de dire laquelle manque.
    """
    import importlib.metadata as md

    root = repo_root(args)
    packages: dict[str, str | None] = {}
    for name in ("numpy", "pandas", "yfinance", "scipy", "requests", "pyarrow", "openpyxl"):
        try:
            packages[name] = md.version(name)
        except Exception:  # noqa: BLE001 - absente ou métadonnées illisibles
            packages[name] = None
    try:
        import quantlab

        version = md.version("quantlab")
        package_path = str(Path(quantlab.__file__).resolve().parent)
    except Exception:  # noqa: BLE001
        version, package_path = None, None
    deals = root / DEALS_RELATIVE
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "quantlab_version": version,
        "package_path": package_path,
        "repo_root": str(root),
        "repo_root_exists": root.is_dir(),
        "packages": packages,
        "missing": [k for k, v in packages.items() if v is None],
        "deals_file": str(deals),
        "deals_available": deals.is_file(),
    }


@command("universes")
def universes(args: dict) -> dict:
    """Les univers d'actions proposés, avec leur taille."""
    from quantlab.opportunities import UNIVERSES

    return {
        "universes": [{"name": k, "size": len(v)} for k, v in UNIVERSES.items()],
        "default": "Tout (CAC 40 + zone euro + moyennes FR)",
    }


# ----------------------------------------------------------------------------- affaires


@command("deals_read")
def deals_read(args: dict) -> dict:
    """Relit le fichier des bonnes affaires produit par la tâche quotidienne.

    Le fichier contient des ``NaN`` (écrits par ``DealsResult.to_json``), que ``JSON.parse``
    refuse : on le relit en Python, où ils sont valides, et ``jsonable`` les met à ``null``.
    """
    path = args.get("path")
    file = Path(path).expanduser() if isinstance(path, str) and path.strip() else None
    if file is None:
        file = repo_root(args) / DEALS_RELATIVE
    if not file.is_file():
        raise BridgeError(
            "NO_DEALS",
            f"Aucun fichier de bonnes affaires à {file}. "
            "Mets le dépôt à jour, ou lance un nouveau calcul.",
        )
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BridgeError(
            "BAD_DEALS_FILE", f"Fichier des bonnes affaires illisible : {exc}"
        ) from exc
    raw["source_file"] = str(file)
    raw["source_mtime"] = file.stat().st_mtime
    return raw


@command("deals_history")
def deals_history(args: dict) -> dict:
    """Les dates disponibles dans l'historique, de la plus récente à la plus ancienne."""
    folder = repo_root(args) / HISTORY_RELATIVE
    if not folder.is_dir():
        return {"dates": [], "folder": str(folder)}
    dates = sorted((p.stem for p in folder.glob("*.json")), reverse=True)
    return {"dates": dates, "folder": str(folder)}


@command("deals_rebuild")
def deals_rebuild(args: dict) -> dict:
    """Recalcule les bonnes affaires maintenant (plusieurs minutes, réseau nécessaire)."""
    from quantlab.deals import build_deals
    from quantlab.opportunities import UNIVERSES

    name = get_choice(args, "universe", list(UNIVERSES), "Tout (CAC 40 + zone euro + moyennes FR)")
    write = get_bool(args, "write", True)
    result = build_deals(UNIVERSES[name], on_progress=progress)
    out = repo_root(args) / DEALS_RELATIVE
    if write:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result.to_json(), encoding="utf-8")
        history = repo_root(args) / HISTORY_RELATIVE
        history.mkdir(parents=True, exist_ok=True)
        (history / f"{result.date}.json").write_text(result.to_json(), encoding="utf-8")
    return {"universe": name, "written_to": str(out) if write else None, "result": result}


# ----------------------------------------------------------------------------- Buffett


def _dcf_params(args: dict):
    from quantlab.buffett import DCFParams

    return DCFParams(
        discount=get_float(args, "discount", 0.10),
        growth=get_float(args, "growth", 0.0),
        terminal_growth=get_float(args, "terminal_growth", 0.02),
        horizon=get_int(args, "horizon", 10, 1, 50),
        fcf_years=get_int(args, "fcf_years", 3, 1, 20),
    )


@command("buffett")
def buffett(args: dict) -> dict:
    """Les 3 tests, la vraie valeur et le verdict pour une action."""
    from quantlab.buffett import analyze
    from quantlab.buffett.provider import fetch_fundamentals
    from quantlab.opportunities import classify, fetch_ohlcv, tech_for
    from quantlab.quality import quality_report

    ticker = need_str(args, "ticker").upper()
    progress(0.1, f"Comptes de {ticker}…")
    fundamentals = _fetch_fundamentals(fetch_fundamentals, ticker)
    report = analyze(fundamentals, _dcf_params(args))
    quality = quality_report(fundamentals)

    tech = None
    if get_bool(args, "with_technical", True):
        progress(0.6, "Cours et indicateurs techniques…")
        try:
            # tech_for est l'adaptateur du projet : il connaît la forme rendue par fetch_ohlcv.
            tech = tech_for(fetch_ohlcv([ticker], period="5y"), ticker)
        except Exception as exc:  # noqa: BLE001 - l'analyse Buffett vaut sans la technique
            print(f"Indicateurs techniques indisponibles : {exc}", file=sys.stderr)

    opportunity = classify(report, get_float(args, "margin", 0.30), tech, quality=quality)
    progress(1.0, "Terminé")
    return {
        "ticker": ticker,
        "fundamentals": fundamentals,
        "report": report,
        "quality": _quality_payload(quality),
        "technical": tech,
        "opportunity": opportunity,
    }


def _quality_payload(quality) -> dict:
    """`asdict` ignore les propriétés : score, libellé et alerte doivent être ajoutés à la main."""
    return {
        "score": quality.score,
        "altman_alert": quality.altman_alert,
        "piotroski": {
            "points": quality.piotroski.points,
            "available": quality.piotroski.available,
            "score": quality.piotroski.score,
            "label": quality.piotroski.label,
            "criteria": quality.piotroski.criteria,
        },
        "altman": quality.altman,
    }


def _fetch_fundamentals(fetch, ticker: str):
    try:
        return fetch(ticker)
    except Exception as exc:
        raise BridgeError(
            "NO_DATA",
            f"Impossible de récupérer les comptes de {ticker} : {exc}. "
            "Vérifie le code de l'action (ex. AI.PA pour Air Liquide) et ta connexion.",
        ) from exc


# ----------------------------------------------------------------------------- scénarios


@command("scenarios")
def scenarios(args: dict) -> dict:
    """Fourchettes de prix à 6 mois, 1 an et 5 ans par bootstrap par blocs.

    Ce sont des scénarios tirés de l'historique, pas des prédictions : la commande renvoie
    des percentiles et des probabilités, jamais un prix unique.
    """
    import numpy as np

    from quantlab.opportunities import fetch_ohlcv
    from quantlab.scenarios import (
        HORIZONS,
        DriftMode,
        fan_percentiles,
        simulate_equity_paths,
        summarize_horizon,
        trim_warmup,
    )

    ticker = need_str(args, "ticker").upper()
    n_paths = get_int(args, "n_paths", 2000, 200, 20000)
    seed = get_int(args, "seed", 42, 0, 2**31 - 1)
    drift = DriftMode(get_choice(args, "drift", [m.value for m in DriftMode], DriftMode.HALF.value))
    lookback = get_int(args, "lookback_days", 1260, 252, 10000)

    progress(0.15, f"Historique de {ticker}…")
    try:
        frame = fetch_ohlcv([ticker], period=args.get("period", "10y")).get(ticker)
    except Exception as exc:
        raise BridgeError("NO_DATA", f"Cours de {ticker} indisponibles : {exc}") from exc
    if frame is None or frame.empty or "Close" not in frame:
        raise BridgeError("NO_DATA", f"Aucun cours trouvé pour {ticker}.")

    close = frame["Close"].dropna()
    if len(close) < 300:
        raise BridgeError(
            "NOT_ENOUGH_HISTORY",
            f"{ticker} n'a que {len(close)} séances d'historique : il en faut au moins 300 "
            "pour tirer des scénarios qui veuillent dire quelque chose.",
        )
    returns = trim_warmup(close.pct_change().dropna()).iloc[-lookback:]
    spot = float(close.iloc[-1])

    horizon_days = max(HORIZONS.values())
    progress(0.45, f"{n_paths} scénarios…")
    paths = simulate_equity_paths(returns, horizon_days, n_paths, drift=drift, seed=seed)

    out = []
    for label, days in HORIZONS.items():
        if days > horizon_days:
            continue
        s = summarize_horizon(paths, days)
        out.append(
            {
                "label": label,
                "horizon_days": days,
                "summary": s,
                "prices": {
                    "low": spot * (1 + s.p10),
                    "median": spot * (1 + s.p50),
                    "high": spot * (1 + s.p90),
                },
            }
        )

    progress(0.9, "Éventail…")
    fan = _thin(fan_percentiles(paths, horizon_days), 320)
    progress(1.0, "Terminé")
    return {
        "ticker": ticker,
        "spot": spot,
        "as_of": str(close.index[-1])[:10],
        "history_days": len(close),
        "returns_used": len(returns),
        "annualized_vol": float(np.std(returns, ddof=1) * math.sqrt(252)),
        "drift": drift.value,
        "n_paths": n_paths,
        "horizons": out,
        "fan": fan,
    }


# ----------------------------------------------------------------------------- scanner


@command("opportunities")
def opportunities(args: dict) -> dict:
    """Passe un univers au crible : Buffett + qualité + technique, puis classe les actions."""
    from quantlab.buffett.provider import fetch_fundamentals
    from quantlab.opportunities import UNIVERSES, fetch_all, fetch_ohlcv, screen

    name = get_choice(args, "universe", list(UNIVERSES), "CAC 40")
    margin = get_float(args, "margin", 0.30)
    tickers = UNIVERSES[name]

    progress(0.05, f"{len(tickers)} sociétés à analyser…")
    funds, errors = fetch_all(
        tickers,
        fetch_fundamentals,
        on_progress=lambda i, n: progress(0.05 + 0.65 * i / n, f"Comptes : {i}/{n}"),
    )
    if not funds:
        raise BridgeError(
            "NO_DATA",
            "Aucune société n'a pu être analysée. Vérifie ta connexion internet.",
        )
    progress(0.75, "Cours sur 2 ans…")
    try:
        ohlcv = fetch_ohlcv(list(funds), period="2y")
    except Exception as exc:  # noqa: BLE001 - le classement fondamental reste utile
        ohlcv, errors["cours"] = {}, str(exc)
    progress(0.9, "Classement…")
    results = screen(funds, ohlcv, margin=margin, dcf=_dcf_params(args))
    progress(1.0, "Terminé")
    return {
        "universe": name,
        "universe_size": len(tickers),
        "analysed": len(funds),
        "margin": margin,
        "opportunities": results,
        "errors": errors,
    }


# ----------------------------------------------------------------------------- options


def _option_spec(args: dict):
    from quantlab.options import OptionSpec

    spot = get_float(args, "spot", math.nan)
    strike = get_float(args, "strike", math.nan)
    maturity = get_float(args, "maturity", math.nan)
    for label, value in (("spot", spot), ("strike", strike), ("maturity", maturity)):
        if not math.isfinite(value) or value <= 0:
            raise BridgeError(
                "BAD_REQUEST", f"« {label} » doit être un nombre strictement positif."
            )
    vol = get_float(args, "vol", 0.20)
    if vol <= 0:
        raise BridgeError("BAD_REQUEST", "La volatilité doit être strictement positive.")
    return OptionSpec(
        spot=spot,
        strike=strike,
        maturity=maturity,
        rate=get_float(args, "rate", 0.0),
        vol=vol,
        div_yield=get_float(args, "div_yield", 0.0),
        kind=get_choice(args, "kind", ["call", "put"], "call"),
        style=get_choice(args, "style", ["european", "american"], "european"),
    )


@command("pricer")
def pricer(args: dict) -> dict:
    """Prix, grecques, bornes et comparaison des méthodes pour une option.

    Tout est calculé localement : aucune connexion n'est nécessaire.
    """
    from quantlab.options import (
        compare_methods,
        exercise_probability,
        greeks,
        implied_vol,
        intrinsic,
        parity_gap,
        price,
        price_bounds,
        sample_paths,
    )

    spec = _option_spec(args)
    steps = get_int(args, "steps", 500, 10, 5000)
    progress(0.3, "Prix et grecques…")
    low, high = price_bounds(spec)
    out: dict[str, Any] = {
        "spec": spec,
        "price": price(spec, steps),
        "greeks": greeks(spec, steps),
        "intrinsic": float(intrinsic(spec.spot, spec.strike, spec.kind)),
        "bounds": {"low": low, "high": high},
        "exercise_probability": exercise_probability(spec),
        "parity_gap": parity_gap(spec),
    }
    if get_bool(args, "compare", True):
        progress(0.6, "Comparaison des méthodes…")
        out["methods"] = compare_methods(spec)
    if get_bool(args, "paths", True):
        out["paths"] = sample_paths(
            spec,
            n_paths=get_int(args, "n_sample_paths", 60, 5, 400),
            steps=get_int(args, "path_steps", 120, 10, 500),
        )
    market = args.get("market_price")
    if market is not None:
        mp = get_float(args, "market_price", math.nan)
        try:
            out["implied_vol"] = implied_vol(mp, spec, steps=min(steps, 200))
        except Exception as exc:  # noqa: BLE001 - prix hors bornes d'arbitrage
            out["implied_vol"] = None
            out["implied_vol_error"] = str(exc)
    progress(1.0, "Terminé")
    return out


@command("underlying")
def underlying(args: dict) -> dict:
    """Cours, volatilité historique et rendement du dividende, pour préremplir le pricer."""
    from quantlab.options import fetch_underlying

    ticker = need_str(args, "ticker").upper()
    progress(0.3, f"Cours de {ticker}…")
    try:
        data = fetch_underlying(ticker)
    except Exception as exc:
        raise BridgeError("NO_DATA", f"Impossible de récupérer {ticker} : {exc}") from exc
    progress(1.0, "Terminé")
    return {"underlying": data}


# ----------------------------------------------------------------------------- backtest

STRATEGIES = {
    "equal_weight": "Répartition égale (garder les actions)",
    "moving_average": "Croisement de moyennes mobiles",
    "momentum": "Momentum 12-1 mois",
}


@command("strategies")
def strategies(args: dict) -> dict:
    return {"strategies": [{"key": k, "label": v} for k, v in STRATEGIES.items()]}


def _strategy(args: dict):
    from quantlab.strategies import EqualWeight, Momentum, MovingAverageCrossover

    key = get_choice(args, "strategy", list(STRATEGIES), "moving_average")
    if key == "equal_weight":
        return EqualWeight(), key
    if key == "moving_average":
        fast = get_int(args, "fast", 50, 2, 400)
        slow = get_int(args, "slow", 200, 3, 1000)
        if fast >= slow:
            raise BridgeError(
                "BAD_REQUEST", "La moyenne courte doit être plus courte que la moyenne longue."
            )
        return MovingAverageCrossover(fast, slow, get_bool(args, "long_short", False)), key
    lookback = get_int(args, "lookback", 252, 20, 1500)
    skip = get_int(args, "skip", 21, 0, 500)
    if skip >= lookback:
        raise BridgeError("BAD_REQUEST", "« skip » doit être inférieur à « lookback ».")
    return (
        Momentum(
            lookback, skip, get_float(args, "quantile", 0.3), get_bool(args, "long_short", False)
        ),
        key,
    )


@command("backtest")
def backtest(args: dict) -> dict:
    """Rejoue une stratégie sur l'historique et renvoie ses statistiques."""
    from quantlab.backtest.engine import BacktestConfig, run_backtest
    from quantlab.data.loader import load_prices
    from quantlab.metrics import drawdown_series, summary_stats

    tickers = args.get("tickers")
    if not isinstance(tickers, list) or not tickers:
        raise BridgeError("BAD_REQUEST", "Donne au moins une action dans « tickers ».")
    if len(tickers) > 40:
        raise BridgeError("BAD_REQUEST", "40 actions au maximum par backtest.")
    tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
    start = need_str(args, "start")

    strategy, key = _strategy(args)
    config = BacktestConfig(
        commission_bps=get_float(args, "commission_bps", 5.0),
        slippage_bps=get_float(args, "slippage_bps", 2.0),
        rebalance=args.get("rebalance", "ME") or None,
        execution_lag=get_int(args, "execution_lag", 1, 1, 10),
        risk_free_rate=get_float(args, "risk_free_rate", 0.0),
    )

    progress(0.2, "Téléchargement des cours…")
    try:
        prices = load_prices(
            tickers,
            start,
            args.get("end") or None,
            cache_dir=repo_root(args) / "data_cache",
        )
    except Exception as exc:
        raise BridgeError("NO_DATA", f"Cours indisponibles : {exc}") from exc

    progress(0.6, "Backtest…")
    result = run_backtest(prices, strategy, config)
    equity = result.equity
    progress(0.95, "Statistiques…")
    return {
        "strategy": key,
        "tickers": list(prices.columns),
        "start": str(prices.index[0])[:10],
        "end": str(prices.index[-1])[:10],
        "stats": summary_stats(result.returns, periods_per_year=config.periods_per_year),
        "equity": _thin(equity),
        "drawdown": _thin(drawdown_series(result.returns)),
        "total_costs": float(result.costs.sum()),
        "average_turnover": float(result.turnover.mean()),
    }


# ----------------------------------------------------------------------------- M&A

MA_SOURCES = [
    {"key": "listed", "label": "Société cotée (Yahoo Finance)"},
    {"key": "table", "label": "Saisie ou import Excel"},
    {"key": "unlisted", "label": "Société non cotée (INPI + BODACC)"},
]


@command("ma_sources")
def ma_sources(args: dict) -> dict:
    """Les trois origines possibles des comptes, et ce qui est configuré pour chacune."""
    return {"sources": MA_SOURCES, "inpi_configured": _inpi_credentials(args) is not None}


def _inpi_credentials(args: dict | None = None) -> tuple[str, str] | None:
    """Identifiants INPI, lus hors du code : jamais commités, jamais dans l'application.

    Deux origines, dans l'ordre : le fichier de secrets que Streamlit utilise déjà en local
    (``.streamlit/secrets.toml``, ignoré par git), puis les variables d'environnement.
    """
    import contextlib
    import os

    path = repo_root(args) / ".streamlit" / "secrets.toml"
    if path.is_file():
        # Fichier absent, illisible ou mal formé : on passe aux variables d'environnement.
        with contextlib.suppress(Exception):
            import tomllib

            section = tomllib.loads(path.read_text(encoding="utf-8")).get("inpi", {})
            user, pwd = section.get("username", ""), section.get("password", "")
            if user and pwd:
                return user, pwd
    user, pwd = os.environ.get("INPI_USERNAME", ""), os.environ.get("INPI_PASSWORD", "")
    return (user, pwd) if user and pwd else None


# ----------------------------------------------------------------------------- recherches


@command("search_listed")
def search_listed(args: dict) -> dict:
    """Cherche une société cotée par son nom ou son code, petites valeurs comprises."""
    from quantlab.buffett.provider import DataUnavailable, search_companies

    query = need_str(args, "query")
    try:
        found = search_companies(query)
    except DataUnavailable as exc:
        raise BridgeError("NO_DATA", str(exc)) from exc
    if not found:
        # Un code saisi directement reste utilisable même si la recherche ne renvoie rien.
        found = [{"symbol": query.upper(), "name": f"Code saisi : {query.upper()}", "exchange": ""}]
    return {"query": query, "results": found}


@command("search_fr")
def search_fr(args: dict) -> dict:
    """Cherche une société française par son nom ou son SIREN (base Recherche d'entreprises)."""
    from quantlab.valuation.inpi import INPIError, search_companies_fr

    query = need_str(args, "query")
    try:
        hits = search_companies_fr(query)
    except INPIError as exc:
        raise BridgeError("NO_DATA", str(exc)) from exc
    return {
        "query": query,
        "results": hits,
        "inpi_configured": _inpi_credentials(args) is not None,
    }


@command("bodacc")
def bodacc(args: dict) -> dict:
    """Annonces légales d'une société : procédures collectives et dépôts de comptes."""
    from quantlab.valuation.bodacc import BodaccError, company_notices

    siren = need_str(args, "siren")
    try:
        notices = company_notices(siren)
    except BodaccError as exc:
        raise BridgeError("BODACC", str(exc)) from exc
    return {
        "siren": notices.siren,
        "count": notices.count,
        "collective": notices.collective,
        "filings": notices.filings,
        "filings_sentence": notices.filings_sentence,
    }


@command("bodacc_sales")
def bodacc_sales(args: dict) -> dict:
    """Cessions de fonds de commerce publiées au BODACC, pour situer un prix de marché."""
    from quantlab.valuation.bodacc import BodaccError, default_since, price_summary, search_sales

    keywords = need_str(args, "keywords")
    department = str(args.get("department") or "").strip()
    since = str(args.get("since") or "").strip() or default_since()
    try:
        sales = search_sales(keywords, department, since)
    except BodaccError as exc:
        raise BridgeError("BODACC", str(exc)) from exc
    return {
        "keywords": keywords,
        "department": department,
        "since": since,
        "sales": sales,
        "summary": price_summary(sales),
    }


# ----------------------------------------------------------------------------- tableau


@command("ma_template")
def ma_template(args: dict) -> dict:
    """Modèle de saisie : les lignes attendues et un exemple chiffré de PME."""
    from quantlab.valuation import TEMPLATE_HELP, TEMPLATE_ROWS, template_frame

    return {"table": template_frame(), "rows": list(TEMPLATE_ROWS), "help": TEMPLATE_HELP}


@command("ma_read_file")
def ma_read_file(args: dict) -> dict:
    """Lit un modèle rempli (.xlsx ou .csv) envoyé par l'application, encodé en base64."""
    import base64
    import binascii

    from quantlab.valuation import read_table_file

    filename = need_str(args, "filename")
    raw = args.get("content_base64")
    if not isinstance(raw, str) or not raw:
        raise BridgeError("BAD_REQUEST", "Aucun contenu de fichier reçu.")
    try:
        content = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BridgeError("BAD_REQUEST", f"Fichier illisible : {exc}") from exc
    try:
        return {"filename": filename, "table": read_table_file(content, filename)}
    except ValueError as exc:
        raise BridgeError("BAD_FILE", str(exc)) from exc


def _table_from_payload(args: dict):
    """Reconstruit le tableau de saisie envoyé par l'application."""
    import pandas as pd

    table = args.get("table")
    if not isinstance(table, dict):
        raise BridgeError("BAD_REQUEST", "Le tableau des comptes est manquant.")
    index, columns, rows = table.get("index"), table.get("columns"), table.get("rows")
    if not (isinstance(index, list) and isinstance(columns, list) and isinstance(rows, list)):
        raise BridgeError("BAD_REQUEST", "Le tableau doit porter index, columns et rows.")
    if len(rows) != len(index) or any(len(r) != len(columns) for r in rows):
        raise BridgeError("BAD_REQUEST", "Le tableau est incohérent : lignes et colonnes.")
    frame = pd.DataFrame(rows, index=[str(i) for i in index], columns=[str(c) for c in columns])
    return frame.apply(pd.to_numeric, errors="coerce")


def _company_from_table(args: dict, name: str, industry: str = ""):
    from quantlab.valuation import from_table

    try:
        fin = from_table(
            _table_from_payload(args),
            name,
            get_float(args, "debt", 0.0),
            get_float(args, "cash", 0.0),
            get_float(args, "minorities", 0.0),
            # Le nombre d'actions est facultatif : absent ou nul, il reste inconnu (NaN),
            # ce qui laisse la valorisation s'exprimer en total plutôt que par action.
            get_float(args, "shares", 0.0) or math.nan,
            get_float(args, "tax_rate", 0.25),
            (str(args.get("currency") or "EUR").upper()[:3]) or "EUR",
        )
    except (ValueError, KeyError) as exc:
        raise BridgeError("INCOMPLETE_TABLE", f"Comptes incomplets : {exc}") from exc
    if industry:
        fin.industry = industry
    return fin


# ----------------------------------------------------------------------------- valorisation


@command("ma_listed")
def ma_listed(args: dict) -> dict:
    """Valorise une société cotée à partir des comptes publiés sur Yahoo Finance."""
    from quantlab.valuation import from_yahoo

    ticker = need_str(args, "ticker").upper()
    progress(0.1, f"Comptes de {ticker}…")
    try:
        fin = from_yahoo(ticker)
    except Exception as exc:
        raise BridgeError("NO_DATA", f"Comptes de {ticker} indisponibles : {exc}") from exc
    if not fin.revenue:
        raise BridgeError(
            "NO_DATA",
            f"Yahoo Finance ne publie pas de compte de résultat pour {ticker} : "
            "la valorisation ne peut pas démarrer.",
        )
    return _value_company(fin, args)


@command("ma_from_table")
def ma_from_table(args: dict) -> dict:
    """Valorise une société à partir d'un tableau saisi ou importé (montants en millions)."""
    name = str(args.get("name") or "").strip() or "Société non cotée"
    progress(0.2, "Lecture du tableau…")
    fin = _company_from_table(args, name)
    # Sans cours de Bourse ni secteur Yahoo, les comparables n'ont pas de point de départ.
    args = {**args, "with_peers": args.get("with_peers", False)}
    return _value_company(fin, args)


@command("ma_unlisted")
def ma_unlisted(args: dict) -> dict:
    """Comptes annuels d'une société française, récupérés à l'INPI.

    Ne valorise pas : renvoie le tableau et les postes de bilan, que l'application affiche
    et laisse corriger avant d'appeler ``ma_from_table``.
    """
    from quantlab.valuation.bodacc import BodaccError, company_notices
    from quantlab.valuation.inpi import INPIClient, INPIError

    siren = need_str(args, "siren")
    name = str(args.get("name") or "").strip()

    progress(0.2, "Annonces légales…")
    notices, bodacc_error = None, ""
    try:
        notices = company_notices(siren)
    except BodaccError as exc:
        bodacc_error = str(exc)

    credentials = _inpi_credentials(args)
    if credentials is None:
        raise BridgeError(
            "NO_INPI_CREDENTIALS",
            "Identifiants INPI absents. Ajoute-les dans "
            f"{repo_root(args) / '.streamlit' / 'secrets.toml'}, section [inpi], avec username "
            "et password — ce fichier est ignoré par git, rien ne part sur GitHub.",
        )

    progress(0.5, "Comptes annuels à l'INPI…")
    try:
        table, balance, notes = INPIClient(*credentials).accounts(siren)
    except INPIError as exc:
        extra = f" {notices.filings_sentence}" if notices is not None else ""
        raise BridgeError("NO_ACCOUNTS", f"{exc}{extra}") from exc

    progress(1.0, "Terminé")
    return {
        "siren": siren,
        "name": name,
        "table": table,
        "balance": balance,
        "notes": notes,
        "bodacc": None
        if notices is None
        else {
            "collective": notices.collective,
            "filings": notices.filings,
            "count": notices.count,
            "filings_sentence": notices.filings_sentence,
        },
        "bodacc_error": bodacc_error,
    }


def _value_company(fin, args: dict) -> dict:
    """Le cœur commun aux trois sources : WACC, DCF, comparables, LBO et football field."""
    from quantlab.valuation import (
        DCFAssumptions,
        LBOAssumptions,
        WACCInputs,
        central_value,
        default_assumptions,
        default_wacc,
        equity_bridge,
        fetch_peers,
        football_field,
        implied_ranges,
        median_beta,
        peer_multiples,
        run_dcf,
        run_lbo,
        sensitivity,
        suggest_peers,
    )

    peers_wanted = args.get("peers")
    if peers_wanted is None and get_bool(args, "with_peers", True):
        progress(0.3, "Sociétés comparables…")
        peers_wanted = suggest_peers(fin.industry_key, exclude=fin.ticker)
    peers, peer_errors = [], {}
    if peers_wanted and get_bool(args, "with_peers", True):
        progress(0.45, f"{len(peers_wanted)} comparables…")
        peers, peer_errors = fetch_peers([str(t).upper() for t in peers_wanted][:12])

    progress(0.7, "Hypothèses et DCF…")
    d = default_assumptions(fin)
    a = DCFAssumptions(
        years=get_int(args, "years", d.years, 1, 15),
        growth_start=get_float(args, "growth_start", d.growth_start),
        terminal_growth=get_float(args, "terminal_growth", d.terminal_growth),
        ebitda_margin=get_float(args, "ebitda_margin", d.ebitda_margin),
        da_pct=get_float(args, "da_pct", d.da_pct),
        capex_pct=get_float(args, "capex_pct", d.capex_pct),
        nwc_pct_of_growth=get_float(args, "nwc_pct_of_growth", d.nwc_pct_of_growth),
        tax_rate=get_float(args, "dcf_tax_rate", d.tax_rate),
        terminal_method=get_choice(
            args, "terminal_method", ["gordon", "exit_multiple"], d.terminal_method
        ),
        exit_multiple=get_float(args, "exit_multiple", d.exit_multiple),
        mid_year=get_bool(args, "mid_year", d.mid_year),
    )
    wd = default_wacc(fin, median_beta(peers))
    w = WACCInputs(
        risk_free=get_float(args, "risk_free", wd.risk_free),
        equity_premium=get_float(args, "equity_premium", wd.equity_premium),
        beta=get_float(args, "beta", wd.beta),
        size_premium=get_float(args, "size_premium", wd.size_premium),
        cost_of_debt=get_float(args, "cost_of_debt", wd.cost_of_debt),
        debt_weight=get_float(args, "debt_weight", wd.debt_weight),
        tax_rate=get_float(args, "wacc_tax_rate", wd.tax_rate),
    )
    if a.terminal_method == "gordon" and a.terminal_growth >= w.wacc:
        raise BridgeError(
            "BAD_REQUEST",
            f"La croissance à l'infini ({a.terminal_growth:.1%}) doit rester sous le WACC "
            f"({w.wacc:.1%}), sinon la valeur terminale part à l'infini.",
        )
    dcf = run_dcf(fin, a, w.wacc)
    sens = sensitivity(fin, a, w.wacc)
    illiquidity = get_float(args, "illiquidity", 0.0 if fin.listed else 0.20)
    bridge_ = equity_bridge(dcf.enterprise_value, fin, illiquidity)

    comps = implied_ranges(fin, peer_multiples(peers)) if peers else []

    progress(0.9, "LBO et synthèse…")
    lbo = None
    ebitda0 = fin.ebitda[-1] if fin.ebitda else math.nan
    if get_bool(args, "with_lbo", True) and math.isfinite(ebitda0) and ebitda0 > 0:
        la = LBOAssumptions(
            leverage=get_float(args, "leverage", 4.0),
            interest_rate=get_float(args, "interest_rate", 0.07),
            years=get_int(args, "lbo_years", 5, 1, 10),
            exit_multiple=get_float(args, "lbo_exit_multiple", 8.0),
        )
        try:
            lbo = {"assumptions": la, "result": run_lbo(dcf.enterprise_value, dcf, ebitda0, la)}
        except Exception as exc:  # noqa: BLE001 - un LBO infaisable n'invalide pas le DCF
            lbo = {"assumptions": la, "error": str(exc)}

    ranges = football_field(fin, dcf.enterprise_value, sens, comps, [], None, illiquidity)
    low, high = central_value(ranges)
    progress(1.0, "Terminé")
    return {
        "ticker": fin.ticker,
        "listed": fin.listed,
        "financials": fin,
        "assumptions": a,
        "wacc_inputs": w,
        "wacc": w.wacc,
        "cost_of_equity": w.cost_of_equity,
        "illiquidity": illiquidity,
        "dcf": dcf,
        "terminal_share": dcf.terminal_share,
        "sensitivity": sens,
        "bridge": bridge_,
        "peers": peers,
        "peer_errors": peer_errors,
        "comparables": comps,
        "lbo": lbo,
        "football_field": ranges,
        "central": {"low": low, "high": high},
        "per_share": {
            "low": low / fin.shares if fin.shares and math.isfinite(fin.shares) else math.nan,
            "high": high / fin.shares if fin.shares and math.isfinite(fin.shares) else math.nan,
            "price": fin.price,
        },
    }


def _thin(series, max_points: int = 1200):
    """Réduit une série au nombre de points qu'un graphique peut afficher.

    Un backtest sur 20 ans fait 5 000 points : les transmettre tous alourdit la réponse
    sans rien changer à l'écran.
    """
    if len(series) <= max_points:
        return series
    step = len(series) // max_points + 1
    return series.iloc[::step]
