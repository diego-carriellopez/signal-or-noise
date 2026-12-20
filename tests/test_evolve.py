"""The evolutionary search, and the arithmetic that stops it lying.

An evolutionary strategy generator is a multiple-testing machine: every
generation multiplies the trials, and on this project's 2,178 days of daily
history the best member of a population of 1,000 pure-noise strategies scores
a Sharpe of 1.33 -- above anything the published desk ever produced. So the
tests that matter here are not about breeding. They are about whether the
trial count is honest.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import evolve, genome, verify

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"


@pytest.fixture(scope="module")
def closes():
    if not PANEL.exists():
        pytest.skip("panel not built")
    return pickle.loads(PANEL.read_bytes()).closes().loc["2021-01-01":"2024-12-31"]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# --- the genome -------------------------------------------------------------

def test_every_genome_in_the_space_is_expressible(closes):
    """A gene value that raises is not an agent, and the space must be agents.

    vol_window used to include 10, below signals.realised_vol's min_periods of
    20, so part of the advertised space could not be built at all.
    """
    from itertools import product
    short = closes.iloc[:400]
    for fam in genome.FAMILIES:
        genes = genome.ACTIVE_GENES[fam]
        for combo in product(*(genome.GENE_SPACE[g] for g in genes)):
            g = genome.Genome(family=fam, **dict(zip(genes, combo)))
            sig = g.make(short)
            assert sig.shape[1] == short.shape[1]


def test_the_canonical_key_ignores_genes_the_family_does_not_read():
    """Otherwise the population fills with copies and the trial count inflates.

    Inflating it is the flattering direction: a bigger apparent search makes
    any correction built on top look more conservative than it is.
    """
    a = genome.Genome("bh", target_vol=0.2, lookback=30, quantile=0.3)
    b = genome.Genome("bh", target_vol=0.2, lookback=250, quantile=0.5)
    assert a.key() == b.key() and a.uid == b.uid
    c = genome.Genome("bh", target_vol=0.3)
    assert c.key() != a.key()


def test_the_published_desk_is_expressible_as_genomes(closes):
    """Generation zero starts where FINDINGS 17 left off, not somewhere else."""
    from signal_or_noise import desk
    short = closes.iloc[:400]
    by_name = {s.name: s for s in desk.STRATEGIES}
    assert set(genome.SEED_GENOMES) == set(by_name)
    for name, g in genome.SEED_GENOMES.items():
        want = by_name[name].make(short).fillna(0.0).to_numpy()
        got = g.make(short).fillna(0.0).to_numpy()
        # Genome.make applies its own gross cap ROW BY ROW, the desk caps
        # downstream, so the flattened vectors are not parallel even when every
        # day's book is. Compare each day to its own counterpart.
        cos = []
        for a, b in zip(want, got):
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 0 and nb > 0:
                cos.append(float(a @ b / (na * nb)))
        assert cos, f"{name}: no non-empty day"
        assert min(cos) > 0.999, f"{name}: worst daily cosine {min(cos):.5f}"


def test_mutation_always_changes_something(rng):
    """An operator that can return its parent overstates the search's reach."""
    for _ in range(300):
        g = genome.random_genome(rng)
        m = genome.mutate(g, rng)
        assert m.key() != g.key()


def test_crossover_inherits_only_from_its_parents(rng):
    for _ in range(200):
        a, b = genome.random_genome(rng), genome.random_genome(rng)
        c = genome.crossover(a, b, rng)
        assert c.family in (a.family, b.family)
        for gene in genome.ACTIVE_GENES[c.family]:
            assert getattr(c, gene) in (getattr(a, gene), getattr(b, gene))


def test_genomes_round_trip():
    g = genome.Genome("xsmom", lookback=45, quantile=0.4, skip=2, sign=-1)
    assert genome.Genome.from_dict(g.as_dict()).key() == g.key()


# --- the trial count --------------------------------------------------------

def test_effective_trials_is_m_when_independent_and_one_when_identical():
    rng = np.random.default_rng(0)
    n, m = 1500, 15
    indep = pd.DataFrame(rng.standard_normal((n, m)))
    assert verify.effective_trials(indep) == pytest.approx(m, abs=0.5)

    base = rng.standard_normal(n)
    identical = pd.DataFrame({i: base for i in range(m)})
    assert verify.effective_trials(identical) == pytest.approx(1.0, abs=0.01)


def test_effective_trials_counts_a_clone_cluster_once():
    """Ten near-clones plus ten independents is about eleven trials, not twenty."""
    rng = np.random.default_rng(1)
    n = 2000
    base = rng.standard_normal(n)
    clones = {f"c{i}": base + 0.05 * rng.standard_normal(n) for i in range(10)}
    indep = {f"i{i}": rng.standard_normal(n) for i in range(10)}
    eff = verify.effective_trials(pd.DataFrame({**clones, **indep}))
    assert 10.0 <= eff <= 14.0, eff


def test_effective_trials_never_exceeds_the_column_count():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.standard_normal((200, 8)))
    assert 1.0 <= verify.effective_trials(df) <= 8.0


def test_a_flat_strategy_is_not_a_trial():
    """It can never be the maximum, so it costs the benchmark nothing."""
    rng = np.random.default_rng(3)
    live = pd.DataFrame(rng.standard_normal((500, 4)))
    with_dead = live.assign(dead=0.0)
    assert verify.effective_trials(with_dead) == pytest.approx(
        verify.effective_trials(live), abs=1e-9)


def test_local_crowding_separates_a_clone_from_a_loner():
    rng = np.random.default_rng(4)
    n = 2000
    base = rng.standard_normal(n)
    cols = {f"clone{i}": base + 0.02 * rng.standard_normal(n) for i in range(8)}
    cols["loner"] = rng.standard_normal(n)
    c = verify.local_crowding(pd.DataFrame(cols))
    assert c["loner"] < 2.0
    assert c["clone0"] > 6.0


# --- the search -------------------------------------------------------------

def test_evolution_never_sees_the_held_out_window(closes, monkeypatch):
    """The whole out-of-sample claim rests on this."""
    cut = "2023-06-30"
    seen = []
    real = evolve.returns_of

    def spy(g, c, costs=None):
        seen.append(c.index[-1])
        return real(g, c, costs)

    monkeypatch.setattr(evolve, "returns_of", spy)
    cfg = evolve.EvolveConfig(generations=3, population=8, seed=0)
    evolve.evolve(closes, cut, cfg)

    train_last = closes.loc[:pd.Timestamp(cut, tz=closes.index.tz)].index[-1]
    is_train = [ts <= train_last for ts in seen]
    assert any(is_train), "expected the search to have evaluated something"
    assert not all(is_train), "expected an out-of-sample pass at the end"
    # The two phases must not interleave: every training evaluation happens
    # before the held-out window is touched even once. That is stronger than
    # checking a maximum, and it is the property the OOS claim rests on.
    first_oos = is_train.index(False)
    assert all(is_train[:first_oos])
    assert not any(is_train[first_oos:])


def test_a_deflated_fitness_cannot_change_who_wins(closes):
    """The result that redirected this work.

    A benchmark computed for the search as a whole is the same number for
    every candidate, and subtracting a constant from every score reorders
    nothing. Pricing a finished result and steering a search are different
    jobs, and only `priced` does the second.
    """
    cut = "2023-06-30"
    out = {}
    for fit in ("sharpe", "deflated"):
        cfg = evolve.EvolveConfig(generations=6, population=14, seed=5,
                                  fitness=fit)
        r = evolve.evolve(closes, cut, cfg)
        out[fit] = (r.best_is, sorted(r.final), r.n_distinct)
    assert out["sharpe"] == out["deflated"]


def test_a_crowding_fitness_does_change_the_search(closes):
    cut = "2023-06-30"
    runs = {}
    for fit in ("sharpe", "priced"):
        cfg = evolve.EvolveConfig(generations=6, population=14, seed=5,
                                  fitness=fit)
        runs[fit] = evolve.evolve(closes, cut, cfg)
    assert sorted(runs["priced"].final) != sorted(runs["sharpe"].final)
    # and it should explore at least as much, not less
    assert runs["priced"].n_distinct >= runs["sharpe"].n_distinct


def test_a_plateau_fitness_scores_the_neighbourhood_not_the_candidate(closes):
    """`plateau` is a real pressure, and not a relabelled Sharpe.

    It uses the same correlation matrix as `priced` with the sign reversed:
    a candidate's score becomes the correlation-weighted mean Sharpe of its
    neighbourhood. Measured over 24 paired seeds it has no effect on
    out-of-sample performance (t = -0.3, FINDINGS 20) -- but "no effect on the
    outcome" is not "no effect on the search", and the two must not be
    confused. This pins the second: the search really does go somewhere else.

    Deliberately NOT asserted: a direction for `n_distinct`. Over 24 full-size
    seeds `plateau` concentrates (158.6 genomes against 165.6) and `priced`
    spreads (193.1), but at test size the gap is one or two genomes and
    changes sign between seeds. Asserting it here would be fitting noise, in
    a file about not doing that.
    """
    cut = "2023-06-30"
    runs = {}
    for fit in ("sharpe", "plateau"):
        cfg = evolve.EvolveConfig(generations=6, population=14, seed=5,
                                  fitness=fit)
        runs[fit] = evolve.evolve(closes, cut, cfg)

    assert sorted(runs["plateau"].final) != sorted(runs["sharpe"].final)

    # Not a passthrough: at least one individual is scored differently from
    # its own Sharpe, and no candidate is charged a haircut.
    pop = list(runs["plateau"].individuals.values())
    assert all(i.benchmark == 0.0 for i in pop)
    assert any(abs(i.fitness - i.sharpe_is) > 1e-9
               for i in pop if np.isfinite(i.sharpe_is))

    # ... and still reproducible.
    again = evolve.evolve(closes, cut, evolve.EvolveConfig(
        generations=6, population=14, seed=5, fitness="plateau"))
    assert sorted(again.final) == sorted(runs["plateau"].final)


def test_a_run_is_reproducible_from_its_seed(closes):
    cut = "2023-06-30"
    cfg = evolve.EvolveConfig(generations=5, population=12, seed=11)
    a = evolve.evolve(closes, cut, cfg)
    b = evolve.evolve(closes, cut, cfg)
    assert a.best_is == b.best_is
    assert sorted(a.final) == sorted(b.final)
    assert a.n_distinct == b.n_distinct


def test_the_phylogeny_is_a_tree_rooted_in_the_founders(closes):
    cfg = evolve.EvolveConfig(generations=6, population=14, seed=2)
    res = evolve.evolve(closes, "2023-06-30", cfg)
    assert res.n_distinct > cfg.population      # the search moved
    for uid, ind in res.individuals.items():
        for p in ind.parents:
            assert p in res.individuals, "a parent must itself be recorded"
        if ind.origin in ("seed", "random"):
            assert ind.parents == []
        else:
            assert ind.parents
        assert evolve.lineage_depth(res, uid) < 1000   # no cycles


def test_the_search_is_crowded_and_the_estimator_says_so(closes):
    """Breeding produces correlated candidates; that is the point of M_eff."""
    cfg = evolve.EvolveConfig(generations=8, population=20, seed=3)
    res = evolve.evolve(closes, "2023-06-30", cfg)
    assert res.effective_trials < res.n_distinct
    assert res.effective_trials >= 1.0


def test_every_individual_is_scored_out_of_sample_not_just_the_winner(closes):
    """Scoring only the winner would make the comparison a selection effect."""
    cfg = evolve.EvolveConfig(generations=4, population=12, seed=7)
    res = evolve.evolve(closes, "2023-06-30", cfg)
    f = res.frame()
    scored = f[f["n_obs"] > 0]
    assert len(scored) > cfg.population
    assert scored["sharpe_oos"].notna().mean() > 0.9


# --- putting the search's output on real accounts ---------------------------

def test_as_specs_keeps_desk_names_and_invents_unique_ones():
    specs = genome.as_specs(genome.SEED_GENOMES)
    assert [s.name for s in specs] == list(genome.SEED_GENOMES)

    rng = np.random.default_rng(3)
    pop = [genome.random_genome(rng) for _ in range(12)]
    ev = genome.as_specs(pop)
    assert len({s.name for s in ev}) == len(ev)
    assert all(s.name.startswith("EVO-") for s in ev)
    # names are filesystem-safe, because the name becomes a file name
    assert all(set(s.name) <= set(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-")
        for s in ev)
    # and a genome appearing twice gets one account, not two
    assert len(genome.as_specs(pop + pop)) == len(ev)


def test_the_desk_cannot_be_staffed_by_ranking_on_the_held_out_window(closes):
    """The guard that keeps the comparison honest.

    `best_genomes` picks who gets employed. Letting it rank on `sharpe_oos`
    would select the agents that happened to work on the very window the desk
    is then measured over -- the comparison would be a selection effect, and a
    flattering one. The only defence is that it is not reachable.
    """
    cfg = evolve.EvolveConfig(generations=4, population=10, seed=2)
    r = evolve.evolve(closes, "2023-06-30", cfg)
    assert len(evolve.best_genomes(r, 3)) == 3
    with pytest.raises(ValueError, match="never saw"):
        evolve.best_genomes(r, 3, by="sharpe_oos")


def test_employing_genomes_trades_only_the_held_out_window(closes, tmp_path):
    """Signals come from all of history; trading starts after the cut.

    If `employ` sliced the frame at `train_end` instead of using `warmup`, a
    250-day lookback would start with a 250-day hole and the desk would be
    measuring a different, blinded strategy for its first year. The check is
    that the slowest genome available has a non-zero book on the FIRST held-out
    day -- which is only possible if it could see the training history.
    """
    cut = "2024-06-30"
    slow = genome.Genome(family="tsmom", lookback=250, scale="vol",
                         vol_window=90)
    res, accts, specs = evolve.employ([slow], closes, cut)

    eq = res.desk_equity
    # Trading starts on the first panel day strictly after the cut. The curve
    # can END early -- a single-agent desk that gets fired stops having
    # history -- so only the start is pinned here.
    assert eq.index[0] == closes.loc[cut:].index[1]
    assert len(eq) <= len(closes.loc[cut:]) - 1

    first_day_book = accts[specs[0].name].history[0]
    assert first_day_book["e"] != pytest.approx(1_000.0, abs=1e-9), (
        "a 250-day lookback had no position on day one: history was sliced")


def test_employing_genomes_never_touches_the_live_desk(closes, tmp_path):
    """The accounts the daily timer ticks are not a scratch pad.

    `livedesk.load_agent` creates missing accounts and `run_live` loads
    existing ones, so an `employ` call that defaulted to `livedesk.STATE_DIR`
    would trade the six published accounts forward inside an experiment --
    and, with `save=True` anywhere downstream, overwrite them.
    """
    from signal_or_noise import livedesk

    before = {p.name: p.read_bytes()
              for p in sorted(livedesk.STATE_DIR.glob("*.json"))} \
        if livedesk.STATE_DIR.exists() else {}

    seen = {}
    real = livedesk.run_live

    def spy(*a, **kw):
        seen["state_dir"] = kw.get("state_dir")
        seen["save"] = kw.get("save")
        return real(*a, **kw)

    livedesk.run_live = spy
    try:
        evolve.employ([genome.Genome(family="bh")], closes, "2024-06-30")
    finally:
        livedesk.run_live = real

    assert seen["save"] is False
    assert seen["state_dir"] is not None
    assert Path(seen["state_dir"]).resolve() != livedesk.STATE_DIR.resolve()

    after = {p.name: p.read_bytes()
             for p in sorted(livedesk.STATE_DIR.glob("*.json"))} \
        if livedesk.STATE_DIR.exists() else {}
    assert after == before


def test_a_desk_of_genomes_is_the_published_desk_when_the_genomes_are(closes,
                                                                      tmp_path):
    """The adapter is a relabelling, not a reimplementation.

    `as_specs(SEED_GENOMES)` must put the SAME six agents on the desk as
    `desk.STRATEGIES`, or every comparison between an evolved desk and the
    published one is comparing two unrelated things.
    """
    from signal_or_noise import desk as desk_mod, livedesk

    cut = "2024-06-30"
    warmup = len(closes.loc[:cut])
    a, _ = livedesk.run_live(closes, specs=genome.as_specs(genome.SEED_GENOMES),
                             state_dir=tmp_path / "a", warmup=warmup, save=False)
    b, _ = livedesk.run_live(closes, specs=desk_mod.STRATEGIES,
                             state_dir=tmp_path / "b", warmup=warmup, save=False)
    assert a.final == b.final
    assert float(a.desk_equity.iloc[-1]) == pytest.approx(
        float(b.desk_equity.iloc[-1]), rel=2e-3)


def test_an_anticorrelated_twin_is_contradiction_not_corroboration():
    """The bug that made the first `plateau` measurement meaningless.

    Weighting a neighbourhood by rho**2 scores +0.9 and -0.9 identically, so a
    genome's neighbours included its own sign-flipped twin -- whose Sharpe is
    roughly the negative of its own. The average pulls every score toward zero
    and the sign gene stops mattering. Measured on real accounts, that version
    staffed desks of six near-clones with mean pairwise |rho| 0.84 and mean rho
    -0.05, which cancel out and earn nothing. The number FINDINGS 20 first
    reported for `plateau` was therefore not a test of plateau-seeking at all.

    A twin pointing the other way is evidence AGAINST, so it gets weight zero.
    """
    idx = pd.date_range("2024-01-01", periods=300, tz="UTC")
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0.002, 0.01, 300), index=idx)
    frame = pd.DataFrame({
        "me": base,
        "twin": -base,                                   # rho = -1
        "friend": base * 0.9 + rng.normal(0, 0.002, 300),  # rho ~ +0.97
    })
    sharpes = pd.Series({"me": 1.0, "twin": -1.0, "friend": 0.8})

    signed = evolve._plateau("me", frame, sharpes, fallback=0.0)
    squared = evolve._plateau("me", frame, sharpes, fallback=0.0, squared=True)

    # The candidate scores ~1.0 and its corroborating friend ~0.8, so a sane
    # neighbourhood mean sits between them -- nowhere near zero.
    assert 0.8 < signed < 1.0
    # The broken version is dragged most of the way to zero by the twin.
    assert squared < 0.4
    assert squared < signed


def test_the_broken_plateau_is_still_reachable(closes):
    """FINDINGS 20 reports its number, so it has to stay reproducible."""
    cut = "2023-06-30"
    runs = {}
    for fit in ("plateau", "plateau-sq"):
        cfg = evolve.EvolveConfig(generations=5, population=12, seed=4,
                                  fitness=fit)
        runs[fit] = evolve.evolve(closes, cut, cfg)
    assert sorted(runs["plateau"].final) != sorted(runs["plateau-sq"].final)


# --- what section 20's correction rests on ----------------------------------

def test_a_cost_override_actually_changes_the_fill():
    """The cost curve is four rows of the same roster at four prices.

    If ``costs=`` were accepted and then ignored, the curve would have come
    back flat and FINDINGS would have reported that cost does not matter.
    It matters a great deal -- the desk breaks even at 12.9bp against an
    assumed 7bp -- so the override has to be shown to reach the fill, not
    merely to be a legal keyword argument.
    """
    from signal_or_noise import paper

    free = paper.Account("free", 10_000.0, taker_fee=0.0, slippage=0.0)
    dear = paper.Account("dear", 10_000.0, taker_fee=0.0035, slippage=0.0015)
    assert free.costs == (0.0, 0.0)
    assert dear.costs == (0.0035, 0.0015)

    # An account that overrides nothing must still read the module default at
    # fill time -- tests/test_livedesk.py zeroes those globals to prove the
    # live replay matches portfolio.backtest, and that only works if the
    # default is read late rather than copied at construction.
    plain = paper.Account("plain", 10_000.0)
    assert plain.taker_fee is None and plain.slippage is None
    assert plain.costs == (paper.TAKER_FEE, paper.SLIPPAGE)

    for acct in (free, dear):
        acct.trade("BTCUSDT", 1.0, 100.0, "2025-01-01", "cost test")

    # Buying one unit at a mark of 100: free fills at the mark and pays nothing,
    # dear crosses the spread (100 * 1.0015) and is charged 35bp of that fill.
    assert free.positions["BTCUSDT"].entry == pytest.approx(100.0)
    assert free.fees_paid == pytest.approx(0.0)
    assert free.equity({"BTCUSDT": 100.0}) == pytest.approx(10_000.0)

    fill = 100.0 * 1.0015
    assert dear.positions["BTCUSDT"].entry == pytest.approx(fill)
    assert dear.fees_paid == pytest.approx(fill * 0.0035)
    # Marked back to 100 the slippage shows up as unrealised loss and the fee
    # as realised: both halves of the override have to bite, not just one.
    assert dear.equity({"BTCUSDT": 100.0}) == pytest.approx(
        10_000.0 - (fill - 100.0) - fill * 0.0035)
    assert dear.equity({"BTCUSDT": 100.0}) < free.equity({"BTCUSDT": 100.0})


def test_the_desk_claim_is_not_stated_of_one_window_alone():
    """Guards the retraction, not the result.

    The +17.5 point figure is real -- the walk-forward reproduces +20.8 at the
    same cut -- but it is a measurement of one 518-day window, and six windows
    give +6.1 at t = +1.61, which is not a result. Any prose that quotes the
    big number without the small one is overclaiming, and this test exists
    because the overclaim was already written once.
    """
    for name in ("FINDINGS.md", "README.md"):
        text = (ROOT / name).read_text()
        for para in text.split("\n\n"):
            if "17.5" not in para:
                continue
            assert "6.1" in para or "six windows" in para or "walk-forward" in para, (
                f"{name}: a paragraph quotes +17.5 points without the "
                f"walk-forward that cut it to +6.1:\n\n{para}"
            )
