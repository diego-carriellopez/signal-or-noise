"""Does the single-cut desk result survive a different window, or a different cost?

FINDINGS section 20 measured one cut date (2025-06-30) and one 518-day held-out
window, and reported +17.5 points of desk return for the evolved roster over a
random one. The caveat written there -- "16 seeds vary the search, not the
market" -- is what this script tests, in two directions:

  * walk-forward: six cut dates six months apart, six seeds each. Varies the
    market.
  * cost curve: one cut, four round-trip costs. Varies the only assumption the
    project cannot verify, because it never submits an order (section 1).

Both arms trade through `livedesk` with the published rules, so an agent that
breaches a risk limit is fired exactly as it would be on the real desk.

Roughly 40 minutes on a Raspberry Pi 4. Run it with `nice`.
"""
import pickle, time
from pathlib import Path

import numpy as np
import pandas as pd

from signal_or_noise import evolve, genome

PANEL = Path("data/_universe/panel_1d.pkl")
OUT = Path("/tmp")
N, SEEDS = 6, range(6)
CUTS = ["2023-06-30", "2023-12-31", "2024-06-30", "2024-12-31",
        "2025-06-30", "2025-12-31"]


def main() -> int:
    """Importing this module must not run 40 minutes of evolution.

    tests/test_scripts_importable.py imports every script in this
    directory, so module-level work becomes suite-level work. This
    script was promoted from a flat throwaway and briefly broke that
    contract: the suite spent 45 minutes re-running the walk-forward.
    """
    closes = pickle.loads(PANEL.read_bytes()).closes().loc["2021-01-01":]
    t0 = time.time()

    # ---------- P5a: walk-forward ----------
    rows = []
    for cut in CUTS:
        held = len(closes.loc[cut:]) - 1
        r, a, s = evolve.employ(genome.SEED_GENOMES, closes, cut)
        pub = evolve.desk_summary(r, a, s)["ret"]
        for seed in SEEDS:
            rng = np.random.default_rng(10_000 + seed)
            rand = genome.distinct(genome.random_genome(rng) for _ in range(60))[:N]
            r, a, s = evolve.employ(rand, closes, cut)
            rnd = evolve.desk_summary(r, a, s)["ret"]

            cfg = evolve.EvolveConfig(generations=12, population=30, seed=seed,
                                      fitness="sharpe")
            ev = evolve.evolve(closes, cut, cfg)
            top = evolve.best_genomes(ev, N)
            r, a, s = evolve.employ(top, closes, cut)
            evo = evolve.desk_summary(r, a, s)["ret"]

            rows.append({"cut": cut, "held_days": held, "seed": seed,
                         "published": pub, "random": rnd, "evolved": evo,
                         "edge": evo - rnd})
            print(f"  {cut}  seed {seed}  evo {evo:+7.1%}  rand {rnd:+7.1%}  "
                  f"pub {pub:+7.1%}  edge {evo-rnd:+6.1%}  {time.time()-t0:.0f}s",
                  flush=True)

    wf = pd.DataFrame(rows); wf.to_json(OUT / "walkforward.json")
    print("\n=== WALK-FORWARD: evolved vs random, by cut ===")
    g = wf.groupby("cut").agg(held=("held_days", "first"),
                              published=("published", "first"),
                              random=("random", "mean"),
                              evolved=("evolved", "mean"),
                              edge=("edge", "mean"),
                              edge_sd=("edge", "std"),
                              wins=("edge", lambda x: int((x > 0).sum())))
    print(g.to_string(float_format=lambda x: f"{x:8.3f}"))
    e = wf["edge"]
    print(f"\npooled edge over {len(e)} cut-seed pairs: mean {e.mean():+.4f} "
          f"sd {e.std():.4f}  positive in {int((e>0).sum())}/{len(e)}")
    per_cut = wf.groupby("cut")["edge"].mean()
    print(f"cut-level edge: mean {per_cut.mean():+.4f} sd {per_cut.std():.4f} "
          f"positive in {int((per_cut>0).sum())}/{len(per_cut)}  "
          f"t {per_cut.mean()/(per_cut.std()/np.sqrt(len(per_cut))):+.2f}")

    # ---------- P5b: cost curve ----------
    print(f"\n=== COST CURVE at 2025-06-30 ===  {time.time()-t0:.0f}s", flush=True)
    LEVELS = [(0.0, 0.0), (0.0005, 0.0002), (0.0015, 0.0005), (0.0035, 0.0015)]
    crows = []
    for seed in SEEDS:
        cfg = evolve.EvolveConfig(generations=12, population=30, seed=seed,
                                  fitness="sharpe")
        ev = evolve.evolve(closes, "2025-06-30", cfg)
        top = evolve.best_genomes(ev, N)          # evolution is cost-blind, so the
        rng = np.random.default_rng(10_000 + seed)  # roster is the same at every level
        rand = genome.distinct(genome.random_genome(rng) for _ in range(60))[:N]
        for fee, slip in LEVELS:
            bp = round((fee + slip) * 1e4)
            r, a, s = evolve.employ(top, closes, "2025-06-30", costs=(fee, slip))
            d = evolve.desk_summary(r, a, s)
            r2, a2, s2 = evolve.employ(rand, closes, "2025-06-30", costs=(fee, slip))
            d2 = evolve.desk_summary(r2, a2, s2)
            crows.append({"bp": bp, "seed": seed, "evolved": d["ret"],
                          "random": d2["ret"], "edge": d["ret"] - d2["ret"],
                          "fees": round(sum(x["equity"] for x in d["agents"].values()), 2)})
            print(f"  seed {seed}  {bp:>2d}bp  evo {d['ret']:+7.1%}  "
                  f"rand {d2['ret']:+7.1%}  edge {d['ret']-d2['ret']:+6.1%}  "
                  f"{time.time()-t0:.0f}s", flush=True)

    cc = pd.DataFrame(crows); cc.to_json(OUT / "costcurve.json")
    print("\n=== COST CURVE ===")
    print(cc.groupby("bp")[["evolved", "random", "edge"]].mean()
          .to_string(float_format=lambda x: f"{x:8.3f}"))
    print("\nedge by cost level:")
    for bp, grp in cc.groupby("bp"):
        e = grp["edge"]
        print(f"  {bp:>2d}bp  mean {e.mean():+.4f}  sd {e.std():.4f}  "
              f"positive {int((e>0).sum())}/{len(e)}  "
              f"t {e.mean()/(e.std()/np.sqrt(len(e))):+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
