#!/usr/bin/env python3
"""Breed trading agents, and make the search pay for itself.

    python scripts/run_evolve.py                       # one run, naive fitness
    python scripts/run_evolve.py --fitness priced      # a corrected search
    python scripts/run_evolve.py --employ 6            # ...on real accounts
    python scripts/run_evolve.py --compare 24          # the experiment
    python scripts/run_evolve.py --exhaustive          # score the whole space

Evolution sees only history up to `--train-end`; everything after it is scored
once, at the end, for every individual that ever existed. Scoring only the
winner would make the comparison between fitness functions a selection effect
in its own right.

Five fitness functions, because the point is to compare them. NONE of the
corrections beats the naive search, so that is the default:

  sharpe    raw in-sample Sharpe. What every strategy generator does, and the
            only one here that is not measurably worse than it.
  deflated  Sharpe minus the whole search's selection benchmark. The obvious
            correction, and provably unable to change which agent wins: the
            haircut is identical for every candidate. Bit-identical results.
  priced    Sharpe minus a benchmark set by how crowded each candidate's own
            neighbourhood is -- a real selection pressure, and a harmful one:
            0.421 against 0.490, paired t = -3.1. Penalising crowding seeks
            isolated genomes, and isolated means idiosyncratic.
  plateau   the correlation-weighted mean Sharpe of a candidate's
            NEIGHBOURHOOD instead of its own -- the same matrix with the sign
            reversed. Indistinguishable on the winner's Sharpe (0.503, paired
            t = +0.2) and clearly worse on a desk: -16.8 points of return,
            t = -13.0, worse in 16 seeds of 16.
  plateau-sq  the above with the sign bug it shipped with. Kept so the number
            FINDINGS 20 reports for it stays reproducible.

--employ is not a demo. The winner's Sharpe cannot tell `sharpe` and `plateau`
apart; six real accounts over the same window separate them by 16.8 points.

See FINDINGS 20.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from signal_or_noise import evolve, genome, verify

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"
OUT = ROOT / "data" / "evolve"


def load_closes(start: str) -> pd.DataFrame:
    if not PANEL.exists():
        print(f"panel not built: {PANEL}", file=sys.stderr)
        raise SystemExit(2)
    return pickle.loads(PANEL.read_bytes()).closes().loc[start:]


def _cfg(a) -> evolve.EvolveConfig:
    return evolve.EvolveConfig(generations=a.generations, population=a.population,
                               elite=a.elite, seed=a.seed, fitness=a.fitness)


def one(a) -> int:
    closes = load_closes(a.start)
    print(f"panel {closes.shape[1]} symbols, {closes.shape[0]:,} bars, "
          f"{closes.index[0].date()} -> {closes.index[-1].date()}")
    print(f"genome space: {genome.space_size():,} agents")
    print(f"train to {a.train_end}, everything after is held out\n")

    def prog(i, n, g):
        print(f"  gen {g['generation']:>2d}  distinct {g['distinct_so_far']:>4d}  "
              f"M_eff {g['effective_trials']:>6.1f}  best SR {g['best_sharpe']:+.2f}  "
              f"fitness {g['best_fitness']:+.2f}  {g['best_label']}", flush=True)

    res = evolve.evolve(closes, a.train_end, _cfg(a), progress=prog)
    s = res.summary()
    print(f"\n  distinct genomes evaluated  {s['distinct_genomes']}")
    print(f"  effective independent trials {s['effective_trials']} "
          f"({s['crowding']}x crowded)")
    print(f"  in-sample winner   {s['best_is_label']}  SR {s['best_is_sharpe']:+.3f}")
    print(f"  ...out of sample                     SR {s['oos_of_is_winner']:+.3f}")
    best_oos = res.individuals[res.best_oos]
    print(f"  best out of sample {best_oos.genome.label}  "
          f"SR {best_oos.sharpe_oos:+.3f} (in-sample rank was {_rank(res, res.best_oos)})")
    if a.employ:
        _employ(a, res, closes)
    if a.out:
        p = res.save(Path(a.out))
        print(f"\n  wrote {p}")
    return 0


def _desk_line(tag: str, s: dict) -> str:
    return (f"  {tag:<12s} ${s['final']:>9,.2f}  {s['ret']:+7.1%}  "
            f"{s['days']:>4d}d  {s['reviews']:>2d} reviews  "
            f"{len(s['fired'])} fired")


def _employ(a, res, closes) -> None:
    """A Sharpe ratio is not a desk. Make the winners trade and find out.

    Both desks run through `livedesk.run_live` on the held-out window only,
    with the same rules and the same 7bp round trip, so the comparison is
    between agents rather than between harnesses.
    """
    print(f"\n--- staffing a desk with the best {a.employ}, held out only ---")
    top = evolve.best_genomes(res, a.employ)
    for g in top:
        print(f"  {g.label}")

    r1, acc1, sp1 = evolve.employ(top, closes, a.train_end)
    s1 = evolve.desk_summary(r1, acc1, sp1)
    r0, acc0, sp0 = evolve.employ(genome.SEED_GENOMES, closes, a.train_end)
    s0 = evolve.desk_summary(r0, acc0, sp0)
    # The control that matters. "Evolved beats published" is mostly a statement
    # about the window; "evolved beats genomes drawn at random from the same
    # space" is a statement about the search. See FINDINGS 20.
    rng = np.random.default_rng(10_000 + a.seed)
    rand = genome.distinct(genome.random_genome(rng)
                           for _ in range(10 * a.employ))[:a.employ]
    r2, acc2, sp2 = evolve.employ(rand, closes, a.train_end)
    s2 = evolve.desk_summary(r2, acc2, sp2)

    print()
    print(_desk_line("published", s0))
    print(_desk_line("random", s2))
    print(_desk_line("evolved", s1))
    print(f"\n  vs random    {s1['ret'] - s2['ret']:+.1%} of starting capital")
    print(f"  vs published {s1['ret'] - s0['ret']:+.1%}")
    print("\n  evolved roster:")
    for n, v in sorted(s1["agents"].items(), key=lambda kv: -kv[1]["ret"]):
        print(f"    {v['label']:<28s} {v['ret']:+8.1%}  {v['status']}")


def _rank(res: evolve.EvolveResult, uid: str) -> str:
    f = res.frame().dropna(subset=["sharpe_is"]).sort_values("sharpe_is",
                                                             ascending=False)
    pos = list(f["uid"]).index(uid) + 1 if uid in set(f["uid"]) else -1
    return f"{pos}/{len(f)}" if pos > 0 else "unscored"


def compare(a) -> int:
    closes = load_closes(a.start)
    rows = []
    for seed in range(a.compare):
        for fit in ("sharpe", "deflated", "priced", "plateau"):
            cfg = evolve.EvolveConfig(generations=a.generations,
                                      population=a.population, elite=a.elite,
                                      seed=seed, fitness=fit)
            r = evolve.evolve(closes, a.train_end, cfg)
            s = r.summary()
            rows.append({"fitness": fit, "seed": seed,
                         "distinct": s["distinct_genomes"],
                         "m_eff": s["effective_trials"],
                         "is": s["best_is_sharpe"],
                         "oos": s["oos_of_is_winner"],
                         "label": s["best_is_label"]})
        print(f"  seed {seed + 1}/{a.compare}", flush=True)

    df = pd.DataFrame(rows)
    agg = df.groupby("fitness").agg(distinct=("distinct", "mean"),
                                    m_eff=("m_eff", "mean"),
                                    IS=("is", "mean"), OOS=("oos", "mean"))
    print("\n" + agg.to_string(float_format=lambda x: f"{x:8.3f}"))

    p = df.pivot(index="seed", columns="fitness")
    print("\npaired differences in out-of-sample Sharpe of the selected winner:")
    for other in ("deflated", "priced", "plateau"):
        d = p[("oos", other)] - p[("oos", "sharpe")]
        n = len(d)
        se = d.std() / np.sqrt(n) if d.std() > 0 else float("nan")
        t = d.mean() / se if se and np.isfinite(se) and se > 0 else float("nan")
        print(f"  {other:<9s} vs sharpe: mean {d.mean():+.4f}  sd {d.std():.4f}  "
              f"t {t:+.2f}  better {int((d > 0).sum())}/{n}  "
              f"worse {int((d < 0).sum())}  identical {int((d == 0).sum())}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(df.to_json(orient="records", indent=1))
        print(f"\n  wrote {a.out}")
    return 0


def exhaustive(a) -> int:
    closes = load_closes(a.start)
    print(f"scoring every one of {genome.space_size():,} genomes "
          f"(about six minutes)\n")
    df = evolve.exhaustive(closes, a.train_end, _cfg(a),
                           progress=lambda i, n, l: print(f"  {i:>5d}/{n}",
                                                          flush=True))
    print(f"\n{len(df):,} scored\n")
    print("top 10 in sample -- what any naive search converges to:")
    print(df.nlargest(10, "sharpe_is")[["label", "sharpe_is", "sharpe_oos"]]
          .to_string(index=False))
    print("\ntop 10 out of sample -- what actually worked after the cut:")
    print(df.nlargest(10, "sharpe_oos")[["label", "sharpe_is", "sharpe_oos"]]
          .to_string(index=False))
    rho = df["sharpe_is"].corr(df["sharpe_oos"], method="spearman")
    print(f"\nin-sample / out-of-sample rank correlation: {rho:+.3f}")
    print(f"median OOS of the top ten in-sample: "
          f"{df.nlargest(10, 'sharpe_is')['sharpe_oos'].median():+.3f}")
    print(f"median OOS of the whole space:       {df['sharpe_oos'].median():+.3f}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(a.out)
        print(f"\n  wrote {a.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--population", type=int, default=30)
    ap.add_argument("--elite", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fitness",
                    choices=("sharpe", "deflated", "priced", "plateau",
                             "plateau-sq"),
                    default="sharpe")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--train-end", default="2025-06-30")
    ap.add_argument("--compare", type=int, metavar="N",
                    help="run all four fitness functions over N seeds")
    ap.add_argument("--exhaustive", action="store_true",
                    help="score every genome in the space")
    ap.add_argument("--employ", type=int, metavar="N", default=0,
                    help="put the best N genomes on real accounts, held-out "
                         "window only, against the published desk")
    ap.add_argument("--out", help="write the result (json, or parquet for "
                                  "--exhaustive)")
    a = ap.parse_args()

    if a.exhaustive:
        return exhaustive(a)
    if a.compare:
        return compare(a)
    return one(a)


if __name__ == "__main__":
    raise SystemExit(main())
