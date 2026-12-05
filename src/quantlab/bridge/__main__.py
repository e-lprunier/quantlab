"""Point d'entrée du pont : une requête JSON sur l'entrée standard, une réponse sur la sortie.

    echo '{"command":"health"}' | python -m quantlab.bridge
    python -m quantlab.bridge --command health
    python -m quantlab.bridge --command pricer --args '{"spot":100,"strike":100,"maturity":1}'

La sortie standard ne contient qu'une seule ligne : l'objet JSON de réponse. Tout le reste
(avertissements de yfinance, lignes d'avancement, traces) part sur la sortie d'erreur, pour
que l'application puisse faire un ``JSON.parse`` sans précaution.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys

from quantlab.bridge.protocol import dispatch, encode


def read_request(argv: argparse.Namespace) -> object:
    if argv.command:
        try:
            args = json.loads(argv.args) if argv.args else {}
        except json.JSONDecodeError as exc:
            return {"__parse_error__": f"« --args » n'est pas du JSON valide : {exc}"}
        return {"command": argv.command, "args": args}
    raw = sys.stdin.read()
    if not raw.strip():
        return {"__parse_error__": "Aucune requête reçue sur l'entrée standard."}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        return {"__parse_error__": f"Requête JSON invalide : {exc}"}


def use_utf8() -> None:
    """Force l'UTF-8 sur les deux sorties.

    Sous Windows, Python écrit dans l'encodage régional (cp1252 en France), qui ne connaît
    ni « → » ni « ≥ » — or les détails de Piotroski et des tests Buffett en contiennent.
    Sans ce réglage, la commande meurt sur un UnicodeEncodeError au moment d'écrire sa
    réponse, et l'application ne reçoit rien.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            # errors="replace" : un caractère exotique ne doit jamais faire perdre la réponse.
            reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    use_utf8()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--command", default="", help="Nom de la commande (sinon : entrée standard)")
    p.add_argument("--args", default="", help="Arguments JSON de la commande")
    p.add_argument("--indent", action="store_true", help="Réponse lisible (mise au point)")
    argv = p.parse_args()

    request = read_request(argv)
    if isinstance(request, dict) and "__parse_error__" in request:
        response = {"ok": False, "code": "BAD_REQUEST", "error": request["__parse_error__"]}
    else:
        # Une bibliothèque tierce qui écrit sur stdout casserait le JSON : on la renvoie
        # sur stderr pendant toute l'exécution de la commande.
        with contextlib.redirect_stdout(sys.stderr):
            response = dispatch(request)

    text = (
        json.dumps(response, ensure_ascii=False, allow_nan=False, indent=2)
        if argv.indent
        else encode(response)
    )
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
    return 0 if response.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
