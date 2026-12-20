"""An evolutionary search that prices its own search.

The easy part of this module is the evolution. Mutation, crossover and
truncation selection are twenty lines and they work on the first try. The part
that decides whether any of it means anything is the fitness function, and it
is the part every strategy-generating system gets wrong.

The problem, in one number
--------------------------
On the 2,178 days of daily history this project actually has, the best member
of a population of 1,000 *pure noise* strategies scores a Sharpe of 1.33.
TREND, the best agent the published desk ever produced, scored 1.11. So a
modest evolutionary run -- 50 agents for 20 generations, two afternoons on a
Raspberry Pi -- will reliably manufacture something that looks better than
anything real here and is nothing at all. Selecting on raw performance is
selecting on noise, and the longer it runs the more convincing the noise gets.

What this does instead
----------------------
Every run reports the Sharpe a search of its own size would produce from noise
alone (`verify.selection_benchmark`). That needs a trial count, and the trial
count is where a breeding process differs from a grid search: the candidates
are not independent. A child that differs from its parent by one lookback is
very nearly the same trial.

So the trial count comes from `verify.effective_trials` -- the Li & Ji (2005)
eigenvalue estimator of the effective number of independent tests, borrowed
from statistical genetics, where linked markers pose exactly this problem. It
is computed over **every distinct genome the search has ever evaluated**, not
over the current generation, because that is what the search has spent. On a
typical run here it reads 166 distinct genomes as 31 effective trials, and
that correction moves the bar a winner must clear from 1.28 down to 0.98.

That much works. The obvious next step -- feeding the correction back into the
fitness so the search itself is steered by it -- does not. Four fitness
functions are implemented because the point is to compare them, and over 24
paired seeds **none of the three corrections beats the naive search**:

===== =============================================== ==================
mode  what it does                                    out of sample
===== =============================================== ==================
sharpe   raw in-sample Sharpe                         0.490 (baseline)
deflated subtract the search's shared benchmark       identical winners
priced   charge each candidate for its own crowding   0.421, t = -3.1
plateau  score the neighbourhood, not the candidate   0.503, t = +0.2
===== =============================================== ==================

`deflated` is a mathematical no-op for selection: the benchmark depends on the
trial count and the sample length, both shared, so it is the same constant for
everyone and subtracting a constant reorders nothing. It is pinned by a test.
`priced` is a genuine pressure and a harmful one -- penalising crowding seeks
isolated genomes, and a genome is isolated because it is idiosyncratic, which
is what fitting noise looks like. `plateau` reverses that sign; it is
indistinguishable from `sharpe` on the winner's Sharpe and loses 16 seeds out
of 16 once the agents have to hold positions. The default is therefore the
naive search. See FINDINGS 20.

Two conclusions the module is built around. **Pricing a finished result and
steering a search are different jobs**; the arithmetic here does the first well
and cannot be made to do the second. And **a Sharpe ratio is not a desk**: the
table above ranks `plateau` level with `sharpe`, while `evolve.employ` -- the
same genomes on real accounts, same window, same seeds -- separates them by
16.8 points of return with a t of -13. Which unit you measure in decides the
answer, so `employ` is not a demo. It is the measurement.

Honest limits
-------------
* The genome space is 2,784 agents, small enough to enumerate exhaustively in
  about six minutes. Evolution's usual advantage -- not having to evaluate
  everything -- does not apply at this scale, and `exhaustive()` exists so the
  search can be checked against the true optimum rather than against itself.
* Evolution sees only `closes[:train_end]`. Everything after is untouched and
  is scored once, at the end. There is one history and it does not grow.
* Pricing the search does not create information. A corrected search on six
  years of daily data will probably decline to endorse anything, which is the
  same answer FINDINGS 16-17 gave and is a result rather than a failure.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import portfolio, verify
from .genome import Genome, SEED_GENOMES, crossover, mutate, random_genome

__all__ = ["EvolveConfig", "Individual", "EvolveResult", "evolve", "exhaustive",
           "returns_of", "lineage_depth"]


@dataclass
class EvolveConfig:
    generations: int = 12
    population: int = 24
    elite: int = 6                  # survive untouched into the next generation
    immigrants: int = 2             # fresh random blood per generation, against
    #                                 a population collapsing onto one lineage
    mutation_rate: float = 0.34
    p_crossover: float = 0.45
    seed: int = 0
    # "sharpe"   raw in-sample Sharpe -- what every strategy generator does
    # "deflated"  Sharpe minus the whole search's benchmark. Kept because it is
    #             the obvious correction and it provably cannot change which
    #             agent is chosen: the haircut is the same for everyone.
    # "priced"    Sharpe minus a benchmark set by how CROWDED each candidate's
    #             own neighbourhood is -- penalising redundancy. Differs per
    #             candidate, so it is a real pressure. Measured: significantly
    #             WORSE out of sample (t = -3.1 over 24 paired seeds).
    # "plateau"   The correlation-weighted mean Sharpe of a candidate's
    #             neighbourhood instead of its own. Same correlation structure,
    #             opposite sign: a candidate whose neighbours also score well
    #             is on a plateau, not a spike. Measured: indistinguishable on
    #             the winner's Sharpe (t = +0.2) and clearly WORSE on a desk
    #             (-16.8 points of return, t = -13.0, worse in 16 seeds of 16).
    #             A neighbourhood average ranks the densest region highest,
    #             not the best one.
    # "plateau-sq" the above with the sign bug it shipped with -- weighting by
    #             rho**2, so a sign-flipped twin counted as a neighbour. Kept
    #             only because FINDINGS 20 reports its number.
    #
    # The default is the NAIVE search, which is an uncomfortable place to land
    # for a module built around correcting one. It is where the measurements
    # put us: every correction here was tried against it and none won. Leaving
    # a corrected fitness as the default because it sounds more responsible
    # would be choosing the story over the result. See FINDINGS 20.
    fitness: str = "sharpe"
    periods_per_year: float = 365.0
    min_obs: int = 120              # below this a Sharpe is not worth scoring
    seed_with_desk: bool = True     # generation 0 starts from the published six

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Individual:
    genome: Genome
    generation: int
    origin: str                     # seed | random | mutation | crossover
    parents: list[str] = field(default_factory=list)
    sharpe_is: float = float("nan")
    fitness: float = float("nan")
    benchmark: float = float("nan")
    n_obs: int = 0
    sharpe_oos: float = float("nan")
    n_obs_oos: int = 0

    @property
    def uid(self) -> str:
        return self.genome.uid

    def as_dict(self) -> dict:
        d = {"uid": self.uid, "label": self.genome.label,
             "generation": self.generation, "origin": self.origin,
             "parents": list(self.parents), "sharpe_is": self.sharpe_is,
             "fitness": self.fitness, "benchmark": self.benchmark,
             "n_obs": self.n_obs, "sharpe_oos": self.sharpe_oos,
             "n_obs_oos": self.n_obs_oos}
        d.update({f"gene_{k}": v for k, v in self.genome.as_dict().items()
                  if k not in ("uid", "label")})
        return d


@dataclass
class EvolveResult:
    cfg: EvolveConfig
    individuals: dict                      # uid -> Individual, the phylogeny
    generations: list[dict]                # per-generation summary
    final: list[str]                       # uids of the last population
    train_end: str
    n_distinct: int                        # trials actually spent
    effective_trials: float                # what they were worth
    best_is: str = ""
    best_oos: str = ""

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([i.as_dict() for i in self.individuals.values()])

    def summary(self) -> dict:
        f = self.frame()
        scored = f[f["n_obs"] > 0]
        return {
            "fitness": self.cfg.fitness,
            "generations": self.cfg.generations,
            "population": self.cfg.population,
            "distinct_genomes": self.n_distinct,
            "effective_trials": round(self.effective_trials, 2),
            "crowding": round(self.n_distinct / max(self.effective_trials, 1), 2),
            "best_is_sharpe": float(scored["sharpe_is"].max()) if len(scored) else float("nan"),
            "best_is_label": (self.individuals[self.best_is].genome.label
                              if self.best_is else ""),
            "oos_of_is_winner": (self.individuals[self.best_is].sharpe_oos
                                 if self.best_is else float("nan")),
            "best_oos_sharpe": float(f["sharpe_oos"].max(skipna=True)),
            "train_end": self.train_end,
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "cfg": self.cfg.as_dict(), "summary": self.summary(),
            "train_end": self.train_end, "final": self.final,
            "generations": self.generations,
            "individuals": [i.as_dict() for i in self.individuals.values()],
        }, indent=1))
        return path


# --- evaluation --------------------------------------------------------------

def returns_of(g: Genome, closes: pd.DataFrame,
               costs: portfolio.Costs | None = None) -> pd.Series:
    """One genome's net daily returns, same costs and lag as the whole repo."""
    costs = costs or portfolio.Costs(apply_funding=False)
    sig = g.make(closes)
    return portfolio.backtest(sig, closes, costs=costs).returns


def _sharpe(r: pd.Series, ppy: float) -> float:
    r = r.replace([np.inf, -np.inf], np.nan).dropna()
    if r.size < 3 or float(r.std()) == 0.0:
        return float("nan")
    return float(r.mean() / r.std() * np.sqrt(ppy))


class _Cache:
    """Returns per genome, computed once. Genomes recur across generations."""

    def __init__(self, closes: pd.DataFrame):
        self.closes = closes
        self.store: dict[tuple, pd.Series] = {}

    def get(self, g: Genome) -> pd.Series:
        k = g.key()
        if k not in self.store:
            self.store[k] = returns_of(g, self.closes)
        return self.store[k]


# --- the search --------------------------------------------------------------

def evolve(closes: pd.DataFrame, train_end: str,
           cfg: EvolveConfig | None = None, progress=None) -> EvolveResult:
    """Breed agents on history up to `train_end`, then score the lot after it.

    Nothing in the loop sees a bar past `train_end`. The out-of-sample pass at
    the end is the only time the held-out window is touched, and it scores
    every individual that ever existed, not just the winner -- otherwise the
    comparison between fitness functions is itself a selection effect.
    """
    cfg = cfg or EvolveConfig()
    closes = closes.sort_index()
    cut = pd.Timestamp(train_end, tz=closes.index.tz)
    train = closes.loc[:cut]
    test = closes.loc[cut:]
    if len(train) < cfg.min_obs * 2:
        raise ValueError(f"only {len(train)} training bars; need "
                         f"{cfg.min_obs * 2}")

    rng = np.random.default_rng(cfg.seed)
    cache = _Cache(train)
    seen: dict[str, Individual] = {}
    cum_returns: dict[str, pd.Series] = {}      # every distinct trial ever
    gens: list[dict] = []

    # --- generation 0
    pop: list[Individual] = []
    if cfg.seed_with_desk:
        for g in SEED_GENOMES.values():
            pop.append(Individual(genome=g, generation=0, origin="seed"))
    while len(pop) < cfg.population:
        pop.append(Individual(genome=random_genome(rng), generation=0,
                              origin="random"))

    for gen in range(cfg.generations):
        pop = _dedupe(pop, seen)
        _score_population(pop, cache, cum_returns, seen, cfg)

        ranked = sorted((i for i in pop if np.isfinite(i.fitness)),
                        key=lambda i: i.fitness, reverse=True)
        eff = verify.effective_trials(pd.DataFrame(cum_returns))
        gens.append({
            "generation": gen,
            "size": len(pop),
            "distinct_so_far": len(cum_returns),
            "effective_trials": round(float(eff), 2),
            "best_fitness": ranked[0].fitness if ranked else float("nan"),
            "best_sharpe": ranked[0].sharpe_is if ranked else float("nan"),
            "best_label": ranked[0].genome.label if ranked else "",
            "median_sharpe": float(np.nanmedian([i.sharpe_is for i in pop])),
        })
        if progress:
            progress(gen, cfg.generations, gens[-1])
        if gen == cfg.generations - 1:
            break

        pop = _next_generation(ranked, rng, cfg, gen + 1)

    # --- out of sample, once, for everybody
    if len(test) > cfg.min_obs:
        oos_cache = _Cache(test)
        for ind in seen.values():
            r = oos_cache.get(ind.genome).replace([np.inf, -np.inf], np.nan).dropna()
            ind.n_obs_oos = int(r.size)
            ind.sharpe_oos = _sharpe(r, cfg.periods_per_year)

    scored = [i for i in seen.values() if i.n_obs > 0 and np.isfinite(i.sharpe_is)]
    best_is = max(scored, key=lambda i: i.sharpe_is).uid if scored else ""
    oos_ok = [i for i in seen.values() if np.isfinite(i.sharpe_oos)]
    best_oos = max(oos_ok, key=lambda i: i.sharpe_oos).uid if oos_ok else ""

    return EvolveResult(
        cfg=cfg, individuals=seen, generations=gens,
        final=[i.uid for i in pop], train_end=str(cut.date()),
        n_distinct=len(cum_returns),
        effective_trials=float(verify.effective_trials(pd.DataFrame(cum_returns))),
        best_is=best_is, best_oos=best_oos)


def _dedupe(pop: list[Individual], seen: dict) -> list[Individual]:
    """One individual per canonical genome, keeping the earliest ancestor.

    A genome that reappears is the same trial, not a new one. Counting it twice
    would inflate the trial count -- and inflating it makes the correction look
    more conservative than it is, which is the flattering direction.
    """
    out, local = [], set()
    for ind in pop:
        if ind.uid in local:
            continue
        local.add(ind.uid)
        out.append(seen.get(ind.uid, ind))
    return out


def _score_population(pop: list[Individual], cache: _Cache,
                      cum: dict[str, pd.Series], seen: dict,
                      cfg: EvolveConfig) -> None:
    for ind in pop:
        if ind.uid not in cum:
            r = cache.get(ind.genome).replace([np.inf, -np.inf], np.nan).dropna()
            ind.n_obs = int(r.size)
            ind.sharpe_is = (_sharpe(r, cfg.periods_per_year)
                             if r.size >= cfg.min_obs else float("nan"))
            if r.size >= cfg.min_obs and float(r.std()) > 0:
                cum[ind.uid] = r
        seen.setdefault(ind.uid, ind)

    if cfg.fitness == "sharpe":
        for ind in pop:
            ind.benchmark = 0.0
            ind.fitness = ind.sharpe_is
        return

    frame = pd.DataFrame(cum) if cum else pd.DataFrame()
    if cfg.fitness == "deflated":
        # One haircut for the whole search. Correct as a verdict, useless as a
        # pressure -- every candidate loses the same amount.
        eff = verify.effective_trials(frame) if len(frame.columns) else 1.0
        n_eff = max(int(round(eff)), 1)
        crowd = {}
    elif cfg.fitness == "priced":
        crowd = (verify.local_crowding(frame) if len(frame.columns)
                 else pd.Series(dtype=float))
        n_eff = None
    elif cfg.fitness in ("plateau", "plateau-sq"):
        # Not a haircut at all: replace each candidate's score by what its
        # whole neighbourhood scores. Penalising crowding drove the search
        # toward isolated genomes, and a genome is isolated because it is
        # idiosyncratic -- which is what fitting noise looks like. Correlation
        # with your neighbours is evidence of robustness when you are
        # SELECTING, even though it is evidence of redundancy when you are
        # PRICING. The two uses of the same matrix pull opposite ways.
        sr = pd.Series({i.uid: i.sharpe_is for i in pop
                        if np.isfinite(i.sharpe_is)})
        hist = pd.Series({u: seen[u].sharpe_is for u in frame.columns
                          if u in seen and np.isfinite(seen[u].sharpe_is)})
        sr = pd.concat([hist, sr[~sr.index.isin(hist.index)]])
        sq = cfg.fitness == "plateau-sq"
        for ind in pop:
            ind.benchmark = 0.0
            ind.fitness = _plateau(ind.uid, frame, sr, ind.sharpe_is,
                                   squared=sq)
        return
    else:
        raise ValueError(f"unknown fitness {cfg.fitness!r}")

    bench: dict[tuple, float] = {}
    for ind in pop:
        if not np.isfinite(ind.sharpe_is) or ind.n_obs <= 0:
            ind.benchmark, ind.fitness = float("nan"), float("nan")
            continue
        k = n_eff if n_eff is not None else max(
            int(round(float(crowd.get(ind.uid, 1.0)))), 1)
        key = (k, ind.n_obs)
        if key not in bench:
            bench[key] = verify.selection_benchmark(k, ind.n_obs,
                                                    cfg.periods_per_year)
        ind.benchmark = bench[key]
        ind.fitness = ind.sharpe_is - ind.benchmark


def _plateau(uid: str, frame: pd.DataFrame, sharpes: pd.Series,
             fallback: float, squared: bool = False) -> float:
    """Correlation-weighted mean Sharpe of a candidate's neighbourhood.

    The weight is the SIGNED correlation, clipped at zero. That detail is the
    whole function, and the first implementation got it wrong: it weighted by
    rho**2, which scores +0.9 and -0.9 identically, so a genome's
    "neighbourhood" included its own sign-flipped twin -- whose Sharpe is
    roughly the negative of its own. Averaging the two pulls every score toward
    zero and makes the sign gene nearly inert. Measured, that version staffed
    desks whose six agents had a mean pairwise |rho| of 0.84 and a mean rho of
    -0.05: six near-clones cancelling each other out, mostly buy-and-hold with
    opposite signs. It earned nothing, for a reason that has nothing to do with
    plateau-seeking.

    An anti-correlated twin is not corroboration, it is contradiction, so it
    gets weight zero. The candidate always carries its own vote at full weight,
    because its correlation with itself is 1.

    `squared=True` reproduces the broken version. It is kept because FINDINGS
    20 reports its number, and a result nobody can reproduce is not a result.
    """
    if uid not in frame.columns or frame.shape[1] < 2:
        return fallback
    rho = frame.corrwith(frame[uid]).dropna()
    w = (rho ** 2) if squared else rho.clip(lower=0.0)
    w = w.reindex(sharpes.index).dropna()
    if w.empty or float(w.sum()) <= 0:
        return fallback
    return float((w * sharpes.reindex(w.index)).sum() / w.sum())


def _next_generation(ranked: list[Individual], rng, cfg: EvolveConfig,
                     gen: int) -> list[Individual]:
    if not ranked:
        return [Individual(genome=random_genome(rng), generation=gen,
                           origin="random") for _ in range(cfg.population)]
    # The elite carry over as THEMSELVES, not as copies. A copy would be a new
    # node in the phylogeny and a new row in the trial count, for a genome
    # already evaluated -- inflating the count with agents nobody searched for.
    elite = ranked[: max(cfg.elite, 1)]
    nxt: list[Individual] = list(elite)

    for _ in range(cfg.immigrants):
        nxt.append(Individual(genome=random_genome(rng), generation=gen,
                              origin="random"))

    pool = ranked[: max(len(ranked) // 2, 2)]
    while len(nxt) < cfg.population:
        if rng.random() < cfg.p_crossover and len(pool) >= 2:
            a, b = (pool[int(rng.integers(len(pool)))] for _ in range(2))
            child = crossover(a.genome, b.genome, rng)
            nxt.append(Individual(genome=child, generation=gen,
                                  origin="crossover", parents=[a.uid, b.uid]))
        else:
            p = pool[int(rng.integers(len(pool)))]
            child = mutate(p.genome, rng, cfg.mutation_rate)
            nxt.append(Individual(genome=child, generation=gen,
                                  origin="mutation", parents=[p.uid]))
    return nxt


def lineage_depth(res: EvolveResult, uid: str) -> int:
    """How many breeding steps separate this individual from a founder."""
    depth, cur, guard = 0, uid, 0
    while guard < 1000:
        ind = res.individuals.get(cur)
        if ind is None or not ind.parents:
            return depth
        cur = ind.parents[0]
        depth += 1
        guard += 1
    return depth


# --- the control the search has to beat --------------------------------------

def exhaustive(closes: pd.DataFrame, train_end: str,
               cfg: EvolveConfig | None = None, progress=None) -> pd.DataFrame:
    """Score every genome in the space. The space is 2,784; this is honest.

    Evolution's claim to usefulness is that it finds good candidates without
    evaluating everything. At this scale that claim is untestable by assertion
    and trivially testable by enumeration, so enumerate.
    """
    from itertools import product
    from .genome import ACTIVE_GENES, FAMILIES, GENE_SPACE

    cfg = cfg or EvolveConfig()
    closes = closes.sort_index()
    cut = pd.Timestamp(train_end, tz=closes.index.tz)
    train, test = closes.loc[:cut], closes.loc[cut:]
    tr_cache, te_cache = _Cache(train), _Cache(test)

    genomes = []
    for fam in FAMILIES:
        genes = ACTIVE_GENES[fam]
        for combo in product(*(GENE_SPACE[g] for g in genes)):
            genomes.append(Genome(family=fam, **dict(zip(genes, combo))))

    rows = []
    for i, g in enumerate(genomes):
        r = tr_cache.get(g).replace([np.inf, -np.inf], np.nan).dropna()
        if r.size < cfg.min_obs:
            continue
        o = te_cache.get(g).replace([np.inf, -np.inf], np.nan).dropna()
        rows.append({"uid": g.uid, "label": g.label, "family": g.family,
                     "sharpe_is": _sharpe(r, cfg.periods_per_year),
                     "sharpe_oos": _sharpe(o, cfg.periods_per_year),
                     "n_obs": int(r.size), "n_obs_oos": int(o.size)})
        if progress and i % 200 == 0:
            progress(i, len(genomes), g.label)
    return pd.DataFrame(rows)


# --- from a Sharpe ratio to a desk ------------------------------------------
#
# Everything above measures candidates on frictionless daily returns. That is
# the right unit for the multiple-testing arithmetic and the wrong unit for a
# claim about a desk: it charges nothing for the round trip, never caps gross
# exposure, and never fires anybody. FINDINGS 18 is the cautionary case -- six
# strategies whose backtest looked fine lost a quarter of their edge to 7bp of
# costs once they held real positions.
#
# So the search's output goes onto real `paper.Account`s through exactly the
# same `livedesk.run_live` the published desk uses, on the held-out window
# only, and we find out.

def best_genomes(result: "EvolveResult", n: int = 6,
                 by: str = "fitness") -> list[Genome]:
    """The n best distinct genomes the search found, by what it was allowed to see.

    `by` may be "fitness" or "sharpe_is" and deliberately not "sharpe_oos":
    ranking on the held-out window would make the comparison that follows a
    selection effect in its own right, which is the exact mistake this module
    exists to measure.
    """
    if by not in ("fitness", "sharpe_is"):
        raise ValueError(f"cannot rank on {by!r}: the search never saw it")
    pool = [i for i in result.individuals.values()
            if np.isfinite(getattr(i, by))]
    pool.sort(key=lambda i: getattr(i, by), reverse=True)
    from .genome import distinct
    return distinct(i.genome for i in pool)[:n]


def employ(genomes, closes: pd.DataFrame, train_end: str,
           names=None, rules=None, state_dir: "Path | None" = None,
           progress=None, costs: "tuple[float, float] | None" = None):
    """Trade a set of genomes on real accounts, over the held-out window only.

    Signals are computed on the FULL history and trading starts after
    `train_end` -- that is what `run_live`'s `warmup` is for. Slicing the
    frame instead would hand a 250-day lookback a 250-day hole and quietly
    measure a different strategy.

    `state_dir` defaults to a throwaway directory. It must never default to
    `livedesk.STATE_DIR`: that holds the six accounts the daily timer is
    ticking, and loading them here would both corrupt the experiment and
    rewrite the published desk.
    """
    import tempfile
    from . import livedesk
    from .genome import as_specs

    specs = as_specs(genomes) if names is None else [
        as_spec_named(g, nm) for g, nm in zip(genomes, names)]
    warmup = int(len(closes.loc[:train_end]))
    if warmup >= len(closes):
        raise ValueError(f"train_end {train_end} leaves no held-out window")

    tmp = Path(state_dir) if state_dir is not None else Path(tempfile.mkdtemp())
    res, accts = livedesk.run_live(closes, specs=specs, rules=rules,
                                   state_dir=tmp, warmup=warmup, save=False,
                                   progress=progress, costs=costs)
    return res, accts, specs


def as_spec_named(g: Genome, name: str):
    from .genome import as_spec
    return as_spec(g, name=name)


def desk_summary(res, accts, specs, rules=None) -> dict:
    """What a desk of these agents actually did, in money."""
    from . import desk as desk_mod
    rules = rules or (res.rules if hasattr(res, "rules") else desk_mod.Rules())
    start = rules.start_capital * len(specs)
    total = float(res.desk_equity.iloc[-1])
    per = {}
    for s in specs:
        a = accts[s.name]
        per[s.name] = {"label": s.blurb.replace("evolved: ", ""),
                       "equity": round(float(a.equity()), 2),
                       "ret": round(float(a.equity()) / rules.start_capital - 1.0, 4),
                       "status": res.final[s.name]}
    fired = [f for r in res.reviews for f in r.fired]
    return {"start": start, "final": round(total, 2),
            "ret": round(total / start - 1.0, 4),
            "days": int(len(res.desk_equity)),
            "reviews": len(res.reviews), "fired": fired,
            "agents": per}
