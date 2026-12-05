"""Sérialisation, registre des commandes et aiguillage du pont."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import Any

PROGRESS_PREFIX = "PROGRESS"


class BridgeError(Exception):
    """Erreur destinée à être affichée telle quelle à l'utilisateur.

    ``code`` est un identifiant stable que l'application peut tester, ``message`` une phrase
    en français que l'utilisateur peut lire.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ----------------------------------------------------------------------------- JSON


def _finite(x: float) -> float | None:
    """``NaN`` et les infinis deviennent ``null`` : ``JSON.parse`` les refuse."""
    return None if not math.isfinite(x) else x


def jsonable(value: Any) -> Any:
    """Convertit en structures JSON les objets du moteur (dataclasses, numpy, pandas).

    Volontairement tolérant : le pont expose des dizaines de types et il vaut mieux
    renvoyer une représentation approchée qu'échouer sur un champ inattendu.
    """
    # Ordre important : bool avant int (bool est un int), dataclass avant Mapping.
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Enum):
        return jsonable(value.value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return _finite(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {k: jsonable(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}

    # numpy / pandas sans les importer : on se fie à l'interface.
    item = getattr(value, "item", None)
    if item is not None and getattr(value, "shape", None) == ():
        return jsonable(item())
    if hasattr(value, "to_dict") and hasattr(value, "index"):  # Series / DataFrame
        return jsonable(_frame_or_series(value))
    if hasattr(value, "tolist"):  # ndarray
        return jsonable(value.tolist())
    if isinstance(value, Sequence):
        return [jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [jsonable(v) for v in value]
    return str(value)


def _frame_or_series(obj: Any) -> Any:
    """Series -> {index, values} ; DataFrame -> {index, columns, rows}.

    Les index sont transformés en texte : une date ou un entier numpy ne survit pas
    tel quel à un aller-retour JSON, et l'application n'en a besoin que pour l'affichage.
    """
    index = [str(i) for i in obj.index]
    if getattr(obj, "ndim", 1) == 1:
        return {"index": index, "values": [jsonable(v) for v in obj.tolist()]}
    return {
        "index": index,
        "columns": [str(c) for c in obj.columns],
        "rows": [[jsonable(v) for v in row] for row in obj.to_numpy().tolist()],
    }


def encode(payload: Any) -> str:
    """JSON sur une seule ligne, sans ``NaN`` : directement lisible par ``JSON.parse``.

    ``ensure_ascii=True`` n'est pas de la prudence excessive : la réponse traverse un tuyau
    dont on ne choisit pas l'encodage de lecture. En n'écrivant que de l'ASCII (les accents
    passent en ``\\uXXXX``, que ``JSON.parse`` restitue), elle survit à n'importe lequel.
    """
    return json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def progress(fraction: float, message: str) -> None:
    """Signale l'avancement sur la sortie d'erreur, que l'application lit en direct."""
    f = min(max(float(fraction), 0.0), 1.0)
    print(f"{PROGRESS_PREFIX} {f:.4f} {message}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- registre

COMMANDS: dict[str, Callable[[dict], Any]] = {}


def command(name: str) -> Callable[[Callable[[dict], Any]], Callable[[dict], Any]]:
    def register(fn: Callable[[dict], Any]) -> Callable[[dict], Any]:
        COMMANDS[name] = fn
        return fn

    return register


def dispatch(request: Any) -> dict:
    """Exécute une requête et renvoie l'enveloppe de réponse.

    Ne lève jamais : toute erreur devient une réponse ``ok: false``, car l'application
    attend exactement un objet JSON sur la sortie standard.
    """
    from quantlab.bridge import handlers  # noqa: F401  (enregistre les commandes)

    if not isinstance(request, dict):
        return _fail("BAD_REQUEST", "La requête doit être un objet JSON.")
    name = request.get("command")
    if not isinstance(name, str) or not name:
        return _fail("BAD_REQUEST", "Il manque le nom de la commande.")
    fn = COMMANDS.get(name)
    if fn is None:
        known = ", ".join(sorted(COMMANDS))
        return _fail("UNKNOWN_COMMAND", f"Commande « {name} » inconnue. Connues : {known}.")
    args = request.get("args") or {}
    if not isinstance(args, dict):
        return _fail("BAD_REQUEST", "« args » doit être un objet JSON.")
    try:
        return {"ok": True, "command": name, "data": jsonable(fn(args))}
    except BridgeError as exc:
        return _fail(exc.code, exc.message, command=name)
    except ModuleNotFoundError as exc:
        return _fail(
            "MISSING_DEPENDENCY",
            f"Bibliothèque Python absente : {exc.name}. "
            "Relance l'installation des dépendances depuis l'application.",
            command=name,
        )
    except KeyboardInterrupt:
        return _fail("CANCELLED", "Calcul interrompu.", command=name)
    except Exception as exc:  # noqa: BLE001 - dernier filet : l'app doit recevoir du JSON
        return _fail("ERROR", f"{type(exc).__name__}: {exc}", command=name)


def _fail(code: str, message: str, command: str | None = None) -> dict:
    out = {"ok": False, "code": code, "error": message}
    if command:
        out["command"] = command
    return out


# ----------------------------------------------------------------------------- arguments


def need_str(args: dict, key: str) -> str:
    v = args.get(key)
    if not isinstance(v, str) or not v.strip():
        raise BridgeError("BAD_REQUEST", f"Argument « {key} » manquant.")
    return v.strip()


def get_float(args: dict, key: str, default: float) -> float:
    v = args.get(key, default)
    if v is None:
        return default
    try:
        f = float(v)
    except (TypeError, ValueError) as exc:
        raise BridgeError("BAD_REQUEST", f"« {key} » doit être un nombre.") from exc
    if not math.isfinite(f):
        raise BridgeError("BAD_REQUEST", f"« {key} » doit être un nombre fini.")
    return f


def get_int(args: dict, key: str, default: int, low: int = 1, high: int = 10_000_000) -> int:
    v = args.get(key, default)
    if v is None:
        return default
    try:
        i = int(v)
    except (TypeError, ValueError) as exc:
        raise BridgeError("BAD_REQUEST", f"« {key} » doit être un entier.") from exc
    if not low <= i <= high:
        raise BridgeError("BAD_REQUEST", f"« {key} » doit être entre {low} et {high}.")
    return i


def get_bool(args: dict, key: str, default: bool) -> bool:
    v = args.get(key, default)
    return default if v is None else bool(v)


def get_choice(args: dict, key: str, choices: Sequence[str], default: str) -> str:
    v = args.get(key, default)
    if v is None:
        return default
    if v not in choices:
        raise BridgeError(
            "BAD_REQUEST", f"« {key} » doit valoir l'une de ces valeurs : {', '.join(choices)}."
        )
    return str(v)
