"""Pont entre le moteur Python de quantlab et l'application de bureau.

L'application de bureau (artifact installé depuis Claude) ne sait pas exécuter de Python
elle-même : elle lance ``python -m quantlab.bridge``, écrit une requête JSON sur l'entrée
standard et lit une réponse JSON sur la sortie standard.

Protocole, volontairement minimal :

* requête  : ``{"command": "buffett", "args": {"ticker": "AI.PA"}}``
* réponse  : ``{"ok": true, "data": ...}`` ou ``{"ok": false, "error": "...", "code": "..."}``
* avancement : lignes ``PROGRESS <fraction> <message>`` sur la sortie d'erreur

Trois règles qui expliquent la forme du code :

1. La sortie standard ne contient *que* la réponse JSON. Les bibliothèques tierces
   (yfinance surtout) écrivent des avertissements sur stdout, ce qui casserait le JSON :
   on détourne donc stdout vers stderr pendant l'exécution de la commande.
2. ``json.dumps`` sait écrire ``NaN``, mais ``JSON.parse`` côté application le refuse.
   Toutes les valeurs non finies sont donc converties en ``null``.
3. Une commande qui échoue renvoie un JSON d'erreur avec un code lisible, jamais une trace
   Python brute : l'application affiche ce message à l'utilisateur.
"""

from quantlab.bridge.protocol import (
    COMMANDS,
    BridgeError,
    dispatch,
    encode,
    jsonable,
)

__all__ = [
    "COMMANDS",
    "BridgeError",
    "dispatch",
    "encode",
    "jsonable",
]
