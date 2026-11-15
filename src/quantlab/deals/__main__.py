"""Calcule les bonnes affaires du jour, les écrit en JSON et les envoie par e-mail.

    python -m quantlab.deals --out data/deals/latest.json --history-dir data/deals/history
    python -m quantlab.deals --email            # envoie aussi le récapitulatif
    python -m quantlab.deals --email --dry-run  # écrit l'e-mail dans un fichier, sans l'envoyer

Les identifiants d'envoi viennent de l'environnement (secrets GitHub Actions), jamais du code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from quantlab.deals import build_deals
from quantlab.deals.mailer import (
    DEFAULT_APP_URL,
    DEFAULT_THRESHOLD,
    MailError,
    render_html,
    select_deals,
    send_daily_email,
)
from quantlab.opportunities import UNIVERSES

DEFAULT_UNIVERSE = "Tout (CAC 40 + zone euro + moyennes FR)"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--universe", default=DEFAULT_UNIVERSE, choices=list(UNIVERSES))
    p.add_argument("--out", default="data/deals/latest.json")
    p.add_argument("--history-dir", default="", help="Dossier où garder une copie datée")
    p.add_argument("--email", action="store_true", help="Envoyer le récapitulatif par e-mail")
    p.add_argument("--dry-run", action="store_true", help="Avec --email : écrire sans envoyer")
    p.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Score minimum des actions reprises dans l'e-mail",
    )
    p.add_argument("--app-url", default=DEFAULT_APP_URL)
    args = p.parse_args()

    result = build_deals(
        UNIVERSES[args.universe], on_progress=lambda x, msg: print(f"[{x:4.0%}] {msg}", flush=True)
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.to_json(), encoding="utf-8")
    if args.history_dir:
        hist = Path(args.history_dir)
        hist.mkdir(parents=True, exist_ok=True)
        (hist / f"{result.date}.json").write_text(result.to_json(), encoding="utf-8")
    n, a, u = len(result.deals), result.analysed, result.universe_size
    print(f"{n} candidates, {a}/{u} analysées -> {out}")

    if args.email:
        kept = len(select_deals(result, args.threshold))
        if args.dry_run:
            preview = out.parent / "email-preview.html"
            preview.write_text(render_html(result, args.threshold, args.app_url), encoding="utf-8")
            print(f"Aperçu de l'e-mail ({kept} action(s)) -> {preview}")
        else:
            try:
                print(
                    send_daily_email(
                        result,
                        threshold=args.threshold,
                        app_url=args.app_url,
                        on_log=lambda line: print(line, flush=True),
                    )
                )
            except MailError as exc:
                # Le calcul a réussi : on signale l'échec d'envoi sans perdre le résultat du jour.
                print(f"::warning::E-mail non envoyé — {exc}")
                raise SystemExit(0) from exc


if __name__ == "__main__":
    main()
