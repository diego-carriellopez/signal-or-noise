"""Build the point-in-time 1d panel and pickle it where the console expects it.

No script to do this survived the recovery, yet `app/server.py` and
`scripts/run_strategies.py` both load `data/_universe/panel_1d.pkl` and refuse
to work without it. This is that missing entry point.

On `--end`: `universe.build` defaults to 2026-09-01, which was the present when
it was written. That default is now useless to the console. `book.build_book`
runs with `use_live=True`, so the panel supplies *membership* only --
`universe.select_at` ranks liquidity over a trailing 30-day window ending at
`asof` (today), while the closes come from `live.panel`. A panel that stops in
September leaves that window empty, `select_at` returns [], and the book comes
back empty with no error to explain why. So the default here runs to the start
of next month and picks up every month the archive has published.

This does not change *which* coins are in the panel: `build` ranks candidates on
`available_months` over the whole archive and on `listed_before`, none of which
depend on `--end`. Extending it only adds bars to the same symbols.

    python scripts/build_panel.py                # 45 symbols, 1d, through last published month
    python scripts/build_panel.py --max-symbols 10 --out data/_universe/panel_small.pkl
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import pandas as pd

from signal_or_noise import universe

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "_universe" / "panel_1d.pkl"


def _default_end() -> str:
    """First day of next month: `load_klines` takes [start, end) at month
    granularity, so this includes every month the archive has published."""
    today = pd.Timestamp.now(tz="UTC").normalize()
    return (today.replace(day=1) + pd.DateOffset(months=1)).strftime("%Y-%m-%d")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default=None, help="default: first day of next month")
    p.add_argument("--max-symbols", type=int, default=45)
    p.add_argument("--min-months", type=int, default=24)
    p.add_argument("--listed-before", default="2023-01")
    p.add_argument("--interval", default="1d")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    end = args.end or _default_end()
    t0 = time.time()
    print(f"building {args.interval} panel  [{args.start}, {end})  "
          f"max_symbols={args.max_symbols}", flush=True)

    panel = universe.build(
        start=args.start,
        end=end,
        max_symbols=args.max_symbols,
        min_months=args.min_months,
        listed_before=args.listed_before,
        interval=args.interval,
        verbose=not args.quiet,
    )

    if not panel.symbols:
        raise SystemExit("build produced an empty panel; refusing to write it")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_bytes(pickle.dumps(panel))
    tmp.replace(args.out)  # atomic: never leave a half-written panel for the console

    spans = [(s, panel.bars[s].index[0], panel.bars[s].index[-1]) for s in panel.symbols]
    last = max(e for _, _, e in spans)
    print(f"\n{len(panel.symbols)} symbols -> {args.out}"
          f"  ({args.out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s)")
    print(f"last bar in panel: {last.date()}")
    print(f"earliest start   : {min(b for _, b, _ in spans).date()}")


if __name__ == "__main__":
    main()
