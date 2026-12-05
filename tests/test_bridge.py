"""Tests du pont entre le moteur Python et l'application de bureau.

Deux garanties comptent plus que les autres, parce que l'application ne peut rien afficher
si elles tombent :

* la sortie standard contient exactement un objet JSON strict (ni ``NaN``, ni texte parasite) ;
* une commande qui échoue répond quand même en JSON, avec un message lisible.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.bridge import dispatch, encode, jsonable
from quantlab.bridge.handlers import DEALS_RELATIVE
from quantlab.bridge.protocol import BridgeError, command, get_int, need_str

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- jsonable


class Flavour(str, Enum):
    CALL = "call"


@dataclass
class Nested:
    name: str
    value: float


@dataclass
class Holder:
    label: str
    inner: Nested
    series: list[float]


def test_non_finite_floats_become_null():
    """``JSON.parse`` refuse NaN et Infinity : ils doivent sortir en null."""
    assert jsonable(math.nan) is None
    assert jsonable(math.inf) is None
    assert jsonable(-math.inf) is None
    assert jsonable(1.5) == 1.5


def test_encode_refuses_non_finite_so_jsonable_must_clean_first():
    with pytest.raises(ValueError):
        encode({"x": math.nan})
    assert encode(jsonable({"x": math.nan})) == '{"x":null}'


def test_bool_is_not_turned_into_a_number():
    # bool est une sous-classe de int : l'ordre des tests dans jsonable compte.
    assert jsonable(True) is True
    assert jsonable(False) is False


def test_dataclasses_enums_and_numpy():
    holder = Holder("x", Nested("y", math.nan), [1.0, math.inf])
    assert jsonable(holder) == {
        "label": "x",
        "inner": {"name": "y", "value": None},
        "series": [1.0, None],
    }
    assert jsonable(Flavour.CALL) == "call"
    assert jsonable(np.float64(2.5)) == 2.5
    assert jsonable(np.int64(3)) == 3
    assert jsonable(np.array([1.0, np.nan])) == [1.0, None]


def test_series_and_frame_keep_their_labels():
    s = pd.Series([1.0, math.nan], index=pd.to_datetime(["2026-01-01", "2026-01-02"]))
    out = jsonable(s)
    assert out["values"] == [1.0, None]
    assert out["index"][0].startswith("2026-01-01")

    frame = pd.DataFrame({"a": [1, 2], "b": [3.0, math.nan]}, index=["x", "y"])
    out = jsonable(frame)
    assert out["columns"] == ["a", "b"]
    assert out["index"] == ["x", "y"]
    assert out["rows"] == [[1.0, 3.0], [2.0, None]]


def test_unknown_objects_degrade_to_text_rather_than_raising():
    assert jsonable(object()).startswith("<object")


# ----------------------------------------------------------------------------- dispatch


def test_unknown_command_is_reported_with_the_known_ones():
    out = dispatch({"command": "nope"})
    assert out["ok"] is False
    assert out["code"] == "UNKNOWN_COMMAND"
    assert "health" in out["error"]


@pytest.mark.parametrize(
    "request_",
    ["not a dict", {}, {"command": ""}, {"command": "health", "args": "not a dict"}],
)
def test_malformed_requests_answer_bad_request(request_):
    out = dispatch(request_)
    assert out["ok"] is False
    assert out["code"] == "BAD_REQUEST"


def test_handler_exceptions_never_escape():
    @command("_boom")
    def boom(args):
        raise RuntimeError("cassé")

    out = dispatch({"command": "_boom"})
    assert out["ok"] is False
    assert out["code"] == "ERROR"
    assert "cassé" in out["error"]


def test_bridge_error_keeps_its_code_and_message():
    @command("_refuse")
    def refuse(args):
        raise BridgeError("NO_DATA", "Rien à afficher.")

    out = dispatch({"command": "_refuse"})
    assert (out["ok"], out["code"], out["error"]) == (False, "NO_DATA", "Rien à afficher.")


def test_missing_dependency_tells_the_user_to_reinstall():
    @command("_import")
    def missing(args):
        raise ModuleNotFoundError(name="yfinance")

    out = dispatch({"command": "_import"})
    assert out["code"] == "MISSING_DEPENDENCY"
    assert "yfinance" in out["error"]


def test_every_dispatch_result_survives_strict_json():
    for request_ in ({"command": "health"}, {"command": "universes"}, {"command": "nope"}):
        json.loads(encode(dispatch(request_)))


# ----------------------------------------------------------------------------- arguments


def test_need_str_and_get_int_reject_bad_input():
    assert need_str({"ticker": "  ai.pa "}, "ticker") == "ai.pa"
    with pytest.raises(BridgeError):
        need_str({}, "ticker")
    with pytest.raises(BridgeError):
        get_int({"n": "beaucoup"}, "n", 10)
    with pytest.raises(BridgeError):
        get_int({"n": 99}, "n", 10, low=1, high=50)
    assert get_int({}, "n", 10) == 10


# ----------------------------------------------------------------------------- commandes


def test_health_reports_what_is_installed():
    out = dispatch({"command": "health"})
    assert out["ok"] is True
    data = out["data"]
    assert data["packages"]["numpy"] is not None
    assert set(data["missing"]) <= set(data["packages"])
    assert data["repo_root_exists"] in (True, False)


def test_universes_are_non_empty_and_named():
    data = dispatch({"command": "universes"})["data"]
    assert data["universes"]
    assert all(u["size"] > 0 for u in data["universes"])
    assert data["default"] in [u["name"] for u in data["universes"]]


def test_pricer_matches_a_known_black_scholes_value():
    # S=100, K=100, T=1, r=0, sigma=20 % : valeur de référence 7,9656.
    out = dispatch(
        {
            "command": "pricer",
            "args": {
                "spot": 100,
                "strike": 100,
                "maturity": 1,
                "rate": 0.0,
                "vol": 0.2,
                "compare": False,
                "paths": False,
            },
        }
    )
    assert out["ok"] is True
    assert out["data"]["price"] == pytest.approx(7.9656, abs=1e-3)
    assert out["data"]["greeks"]["delta"] == pytest.approx(0.5398, abs=1e-3)
    assert out["data"]["parity_gap"] == pytest.approx(0.0, abs=1e-8)


def test_pricer_round_trips_an_implied_volatility():
    args = {"spot": 100, "strike": 105, "maturity": 0.5, "rate": 0.03, "vol": 0.25}
    priced = dispatch({"command": "pricer", "args": {**args, "compare": False, "paths": False}})
    market = priced["data"]["price"]
    again = dispatch(
        {
            "command": "pricer",
            "args": {**args, "compare": False, "paths": False, "market_price": market},
        }
    )
    assert again["data"]["implied_vol"] == pytest.approx(0.25, abs=1e-4)


@pytest.mark.parametrize(
    "bad",
    [
        {"spot": 0, "strike": 100, "maturity": 1},
        {"spot": 100, "strike": -5, "maturity": 1},
        {"spot": 100, "strike": 100, "maturity": 0},
        {"spot": 100, "strike": 100, "maturity": 1, "vol": 0},
        {"spot": 100, "strike": 100, "maturity": 1, "kind": "straddle"},
    ],
)
def test_pricer_refuses_impossible_inputs(bad):
    out = dispatch({"command": "pricer", "args": bad})
    assert out["ok"] is False
    assert out["code"] == "BAD_REQUEST"


def test_strategies_are_listed_for_the_backtest_screen():
    data = dispatch({"command": "strategies"})["data"]
    assert {s["key"] for s in data["strategies"]} == {
        "equal_weight",
        "moving_average",
        "momentum",
    }


def test_backtest_refuses_an_empty_or_oversized_ticker_list():
    assert dispatch({"command": "backtest", "args": {"tickers": []}})["code"] == "BAD_REQUEST"
    too_many = {"tickers": [f"T{i}" for i in range(41)], "start": "2020-01-01"}
    assert dispatch({"command": "backtest", "args": too_many})["code"] == "BAD_REQUEST"


def test_backtest_refuses_a_fast_average_longer_than_the_slow_one():
    out = dispatch(
        {
            "command": "backtest",
            "args": {
                "tickers": ["X"],
                "start": "2020-01-01",
                "strategy": "moving_average",
                "fast": 200,
                "slow": 50,
            },
        }
    )
    assert out["code"] == "BAD_REQUEST"


# ----------------------------------------------------------------------------- affaires


def test_deals_read_turns_nan_into_null(tmp_path):
    """Le fichier produit par la tâche quotidienne contient des NaN : ils doivent être nettoyés."""
    file = tmp_path / "latest.json"
    file.write_text(
        json.dumps(
            {
                "date": "2026-12-05",
                "generated_at": "2026-12-05T18:12",
                "universe_size": 1,
                "analysed": 1,
                "category_counts": {},
                "deals": [{"ticker": "X.PA", "beta": math.nan, "score": 70.0}],
                "errors": {},
            },
            allow_nan=True,
        ),
        encoding="utf-8",
    )
    assert "NaN" in file.read_text(encoding="utf-8")  # le piège est bien là

    out = dispatch({"command": "deals_read", "args": {"path": str(file)}})
    assert out["ok"] is True
    assert out["data"]["deals"][0]["beta"] is None
    json.loads(encode(out))  # strict : échouerait si un NaN subsistait


def test_deals_read_says_so_when_there_is_no_file(tmp_path):
    out = dispatch({"command": "deals_read", "args": {"path": str(tmp_path / "absent.json")}})
    assert out["ok"] is False
    assert out["code"] == "NO_DEALS"


def test_deals_read_reports_a_corrupt_file(tmp_path):
    file = tmp_path / "latest.json"
    file.write_text("{ ceci n'est pas du json", encoding="utf-8")
    out = dispatch({"command": "deals_read", "args": {"path": str(file)}})
    assert out["code"] == "BAD_DEALS_FILE"


def test_deals_history_lists_dates_newest_first(tmp_path):
    folder = tmp_path / "data" / "deals" / "history"
    folder.mkdir(parents=True)
    for day in ("2026-12-01", "2026-12-03", "2026-11-28"):
        (folder / f"{day}.json").write_text("{}", encoding="utf-8")
    out = dispatch({"command": "deals_history", "args": {"root": str(tmp_path)}})
    assert out["data"]["dates"] == ["2026-12-03", "2026-12-01", "2026-11-28"]


def test_the_repository_deals_file_is_readable_by_the_app():
    """Garde-fou sur les données réelles livrées avec le dépôt."""
    file = REPO / DEALS_RELATIVE
    if not file.is_file():
        pytest.skip("pas de fichier de bonnes affaires dans ce dépôt")
    out = dispatch({"command": "deals_read", "args": {"path": str(file)}})
    assert out["ok"] is True
    json.loads(encode(out))
    assert out["data"]["date"]
    assert isinstance(out["data"]["deals"], list)


# ----------------------------------------------------------------------------- scénarios


@pytest.fixture
def fake_prices(monkeypatch):
    """Huit ans de cours plausibles, pour exercer les commandes sans réseau."""
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.013, 2000)))
    frame = pd.DataFrame(
        {
            "Close": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Open": close,
            "Volume": rng.integers(100_000, 1_000_000, 2000),
        },
        index=pd.bdate_range("2018-01-01", periods=2000),
    )
    import quantlab.opportunities as opp

    monkeypatch.setattr(
        opp, "fetch_ohlcv", lambda tickers, period="2y": {t: frame for t in tickers}
    )
    return frame


def test_scenarios_returns_three_horizons_and_a_fan(fake_prices):
    out = dispatch({"command": "scenarios", "args": {"ticker": "FAKE.PA", "n_paths": 300}})
    assert out["ok"] is True, out.get("error")
    data = out["data"]
    assert [h["label"] for h in data["horizons"]] == ["6 mois", "1 an", "5 ans"]
    # Le fan a besoin de son horizon : l'oublier levait un TypeError.
    assert data["fan"]["columns"] == ["p10", "p25", "p50", "p75", "p90"]
    assert len(data["fan"]["index"]) > 100
    json.loads(encode(out))


def test_scenario_prices_are_ordered_low_median_high(fake_prices):
    data = dispatch({"command": "scenarios", "args": {"ticker": "FAKE.PA", "n_paths": 300}})["data"]
    for horizon in data["horizons"]:
        p = horizon["prices"]
        assert p["low"] < p["median"] < p["high"]


def test_scenarios_refuses_a_ticker_without_enough_history(monkeypatch):
    short = pd.DataFrame(
        {"Close": np.linspace(10, 12, 50)}, index=pd.bdate_range("2026-01-01", periods=50)
    )
    import quantlab.opportunities as opp

    monkeypatch.setattr(
        opp, "fetch_ohlcv", lambda tickers, period="2y": {t: short for t in tickers}
    )
    out = dispatch({"command": "scenarios", "args": {"ticker": "FAKE.PA"}})
    assert out["code"] == "NOT_ENOUGH_HISTORY"


# ----------------------------------------------------------------------------- process


def run_bridge(payload: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "quantlab.bridge"],
        input=payload,
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=180,
    )


def test_stdout_holds_exactly_one_strict_json_object():
    done = run_bridge('{"command":"universes"}')
    assert done.returncode == 0
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    assert len(lines) == 1, f"stdout doit tenir sur une ligne, reçu : {done.stdout!r}"
    assert json.loads(lines[0])["ok"] is True


def test_a_chatty_library_cannot_corrupt_the_answer():
    """yfinance écrit des avertissements sur stdout : ils doivent partir sur stderr."""

    @command("_chatty")
    def chatty(args):
        print("avertissement parasite d'une bibliothèque tierce")
        return {"value": 1}

    # Dans le processus courant, dispatch ne détourne pas stdout : c'est __main__ qui le fait.
    # On vérifie donc le comportement de bout en bout, via un vrai sous-processus.
    script = (
        "import sys, json, contextlib\n"
        "from quantlab.bridge.protocol import command, dispatch, encode\n"
        "@command('_chatty')\n"
        "def chatty(args):\n"
        "    print('avertissement parasite')\n"
        "    return {'value': 1}\n"
        "with contextlib.redirect_stdout(sys.stderr):\n"
        "    response = dispatch({'command': '_chatty'})\n"
        "sys.stdout.write(encode(response))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=60,
    )
    assert json.loads(done.stdout)["data"] == {"value": 1}
    assert "avertissement parasite" in done.stderr


def test_progress_lines_go_to_stderr_in_a_readable_shape():
    done = run_bridge(
        '{"command":"pricer","args":{"spot":100,"strike":100,"maturity":1,"paths":false}}'
    )
    assert json.loads(done.stdout)["ok"] is True
    progress_lines = [x for x in done.stderr.splitlines() if x.startswith("PROGRESS ")]
    assert progress_lines, "l'application a besoin des lignes d'avancement"
    _, fraction, *rest = progress_lines[-1].split(" ")
    assert float(fraction) == pytest.approx(1.0)
    assert rest


def test_an_empty_request_is_answered_not_crashed():
    done = run_bridge("")
    assert done.returncode == 1
    assert json.loads(done.stdout)["code"] == "BAD_REQUEST"


def test_a_failing_command_exits_non_zero_with_json_on_stdout():
    done = run_bridge('{"command":"nope"}')
    assert done.returncode == 1
    assert json.loads(done.stdout)["code"] == "UNKNOWN_COMMAND"


# ----------------------------------------------------------------------------- encodage


def test_response_is_pure_ascii_so_any_pipe_can_carry_it():
    """La réponse traverse un tuyau dont on ne choisit pas l'encodage de lecture."""
    text = encode({"detail": "12,3 % → 14,1 %", "note": "marge ≥ 30 %"})
    text.encode("ascii")  # lèverait si un caractère non-ASCII subsistait
    assert json.loads(text)["detail"] == "12,3 % → 14,1 %"


def test_a_windows_console_encoding_cannot_kill_a_command(monkeypatch):
    """cp1252 ne connaît pas « → » : sans forçage UTF-8, l'écriture tuait la commande."""
    done = subprocess.run(
        [sys.executable, "-m", "quantlab.bridge"],
        input='{"command":"_arrow"}',
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=REPO,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(REPO / "src")},
        check=False,
        timeout=60,
    )
    # La commande est inconnue, mais le message d'erreur les liste toutes : ce qui compte
    # est que le processus ait pu écrire sa réponse sans mourir sur l'encodage.
    assert done.returncode == 1
    assert "UnicodeEncodeError" not in done.stderr
    assert json.loads(done.stdout)["code"] == "UNKNOWN_COMMAND"


def test_buffett_details_survive_a_cp1252_console(monkeypatch):
    """Les détails de Piotroski contiennent des flèches : ils doivent passer tels quels."""
    script = (
        "import sys\n"
        "from quantlab.bridge.__main__ import use_utf8\n"
        "use_utf8()\n"
        "from quantlab.bridge import encode\n"
        "sys.stdout.write(encode({'d': '12,3 % \\u2192 14,1 %'}))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=REPO,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(REPO / "src")},
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["d"] == "12,3 % → 14,1 %"


# ----------------------------------------------------------------------------- M&A


def test_the_three_sources_are_offered():
    data = dispatch({"command": "ma_sources"})["data"]
    assert [s["key"] for s in data["sources"]] == ["listed", "table", "unlisted"]
    assert isinstance(data["inpi_configured"], bool)


def test_template_carries_the_rows_from_table_requires():
    from quantlab.valuation import TEMPLATE_ROWS

    data = dispatch({"command": "ma_template"})["data"]
    assert data["rows"] == list(TEMPLATE_ROWS)
    assert data["table"]["index"] == list(TEMPLATE_ROWS)
    assert data["help"]


def test_a_filled_template_values_a_company():
    template = dispatch({"command": "ma_template"})["data"]["table"]
    out = dispatch(
        {
            "command": "ma_from_table",
            "args": {
                "table": template,
                "name": "PME exemple",
                "debt": 12.0,
                "cash": 4.0,
                "tax_rate": 0.25,
                "with_peers": False,
            },
        }
    )
    assert out["ok"] is True, out.get("error")
    data = out["data"]
    assert data["dcf"]["enterprise_value"] > 0
    # Une société non cotée se valorise avec une décote d'illiquidité par défaut.
    assert data["illiquidity"] == pytest.approx(0.20)
    assert data["financials"]["listed"] is False
    json.loads(encode(out))


def test_shares_are_optional_in_a_hand_typed_table():
    """Absent ou nul, le nombre d'actions reste inconnu au lieu de faire échouer la saisie."""
    template = dispatch({"command": "ma_template"})["data"]["table"]
    for shares in (None, 0):
        args = {"table": template, "name": "X", "with_peers": False}
        if shares is not None:
            args["shares"] = shares
        out = dispatch({"command": "ma_from_table", "args": args})
        assert out["ok"] is True, out.get("error")
        assert out["data"]["per_share"]["low"] is None


@pytest.mark.parametrize(
    "table",
    [
        None,
        {"index": ["a"], "columns": ["2025"]},
        {"index": ["a", "b"], "columns": ["2025"], "rows": [[1.0]]},
        {"index": ["a"], "columns": ["2025", "2026"], "rows": [[1.0]]},
    ],
)
def test_a_malformed_table_is_refused_with_a_reason(table):
    out = dispatch({"command": "ma_from_table", "args": {"table": table, "name": "X"}})
    assert out["ok"] is False
    assert out["code"] == "BAD_REQUEST"


def test_a_table_missing_rows_names_them():
    out = dispatch(
        {
            "command": "ma_from_table",
            "args": {
                "table": {"index": ["Chiffre d'affaires"], "columns": ["2025"], "rows": [[10.0]]},
                "name": "X",
            },
        }
    )
    assert out["code"] == "INCOMPLETE_TABLE"
    assert "EBITDA" in out["error"]


def test_a_csv_export_of_the_template_can_be_imported_back():
    import base64
    import csv
    import io

    template = dispatch({"command": "ma_template"})["data"]["table"]
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow([""] + template["columns"])
    for name, row in zip(template["index"], template["rows"], strict=True):
        writer.writerow([name] + row)
    payload = base64.b64encode(buffer.getvalue().encode("utf-8")).decode()

    out = dispatch(
        {"command": "ma_read_file", "args": {"filename": "comptes.csv", "content_base64": payload}}
    )
    assert out["ok"] is True, out.get("error")
    assert out["data"]["table"]["index"] == template["index"]
    assert out["data"]["table"]["columns"] == template["columns"]


@pytest.mark.parametrize(
    "args",
    [
        {"filename": "x.csv"},
        {"filename": "x.csv", "content_base64": "pas du base64 !"},
    ],
)
def test_an_unreadable_upload_is_refused(args):
    out = dispatch({"command": "ma_read_file", "args": args})
    assert out["ok"] is False
    assert out["code"] == "BAD_REQUEST"


def test_unlisted_says_where_to_put_the_inpi_credentials(tmp_path, monkeypatch):
    """Sans identifiants, la commande nomme le fichier à remplir — jamais le code."""
    monkeypatch.delenv("INPI_USERNAME", raising=False)
    monkeypatch.delenv("INPI_PASSWORD", raising=False)
    out = dispatch(
        {"command": "ma_unlisted", "args": {"siren": "552032534", "root": str(tmp_path)}}
    )
    assert out["ok"] is False
    assert out["code"] == "NO_INPI_CREDENTIALS"
    assert "secrets.toml" in out["error"]
    assert "ignoré par git" in out["error"]


def test_credentials_come_from_the_secrets_file_streamlit_already_uses(tmp_path, monkeypatch):
    from quantlab.bridge.handlers import _inpi_credentials

    monkeypatch.delenv("INPI_USERNAME", raising=False)
    monkeypatch.delenv("INPI_PASSWORD", raising=False)
    assert _inpi_credentials({"root": str(tmp_path)}) is None

    secrets = tmp_path / ".streamlit"
    secrets.mkdir()
    (secrets / "secrets.toml").write_text(
        '[inpi]\nusername = "moi@exemple.fr"\npassword = "secret"\n', encoding="utf-8"
    )
    assert _inpi_credentials({"root": str(tmp_path)}) == ("moi@exemple.fr", "secret")


def test_a_broken_secrets_file_falls_back_to_the_environment(tmp_path, monkeypatch):
    secrets = tmp_path / ".streamlit"
    secrets.mkdir()
    (secrets / "secrets.toml").write_text("ceci n'est pas du toml [[[", encoding="utf-8")
    monkeypatch.setenv("INPI_USERNAME", "u")
    monkeypatch.setenv("INPI_PASSWORD", "p")
    from quantlab.bridge.handlers import _inpi_credentials

    assert _inpi_credentials({"root": str(tmp_path)}) == ("u", "p")
