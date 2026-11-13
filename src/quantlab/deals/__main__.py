"""Calcule les bonnes affaires du jour et les écrit en JSON.

python -m quantlab.deals --out data/deals/latest.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from quantlab.deals import build_deals
from quantlab.opportunities import UNIVERSES

DEFAULT_UNIVERSE = "Tout (CAC 40 + zone euro + moyennes FR)"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--universe", default=DEFAULT_UNIVERSE, choices=list(UNIVERSES))
    p.add_argument("--out", default="data/deals/latest.json")
    p.add_argument("--history-dir", default="", help="Dossier où garder une copie datée")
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


if __name__ == "__main__":
    main()
