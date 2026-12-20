"""A heritable description of a trading agent.

The genome is deliberately small and deliberately *not* code. An evolutionary
search over generated source is a search over an unbounded space, and the only
thing that grows faster than the space is the number of trials you have to pay
for -- see FINDINGS 20. Here an agent is a handful of parameters over signals
that already exist in `signal_or_noise.signals` and were already tested, so every
individual in the population is a point in a space whose size is known in
advance and can be priced.

The six agents of `desk.STRATEGIES` are all expressible as genomes, so
generation zero can literally be the current desk. That matters: it makes the
evolutionary run comparable to the published one rather than a separate
universe.

Canonical keys
--------------
Families ignore some genes -- `bh` has no lookback, `tsmom` has no quantile.
Two genomes differing only in a gene their family ignores are the *same trial*
and must not be counted twice, so `Genome.key()` returns only the active genes
and the population deduplicates on it. Without that the search quietly fills
with copies, the trial count inflates, and every correction built on top of it
is wrong in the dangerous direction.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from collections.abc import Mapping
from typing import Any, Iterator

import numpy as np
import pandas as pd

from . import signals

__all__ = ["Genome", "GENE_SPACE", "FAMILIES", "ACTIVE_GENES", "SEED_GENOMES",
           "random_genome", "mutate", "crossover", "space_size",
           "as_spec", "as_specs", "distinct"]

FAMILIES = ("tsmom", "xsmom", "bh")

# Which genes each family actually reads. Everything else is inert baggage that
# the canonical key drops.
ACTIVE_GENES: dict[str, tuple[str, ...]] = {
    "tsmom": ("lookback", "scale", "vol_window", "sign", "gross_cap"),
    "xsmom": ("lookback", "quantile", "skip", "sign", "gross_cap"),
    "bh":    ("target_vol", "vol_window", "sign", "gross_cap"),
}

# The search space, stated up front so its size is a number and not a feeling.
GENE_SPACE: dict[str, tuple] = {
    "family":     FAMILIES,
    "lookback":   (2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180, 250),
    "scale":      ("sign", "vol", "zscore"),
    # 20 is the floor, not a preference: signals.realised_vol defaults to
    # min_periods=20, so a shorter window raises rather than producing a
    # shorter-memory estimate. A gene value that cannot be expressed is not an
    # agent, and the space has to be a space of things that exist.
    "vol_window": (20, 30, 60, 90),
    "quantile":   (0.1, 0.2, 0.3, 0.4, 0.5),
    "skip":       (0, 1, 2, 5),
    "target_vol": (0.10, 0.15, 0.20, 0.30),
    "sign":       (1, -1),
    "gross_cap":  (0.5, 0.75, 1.0),
}


@dataclass(frozen=True)
class Genome:
    family: str = "tsmom"
    lookback: int = 30
    scale: str = "vol"
    vol_window: int = 30
    quantile: float = 0.3
    skip: int = 0
    target_vol: float = 0.20
    sign: int = 1
    gross_cap: float = 1.0

    # ---- identity ------------------------------------------------------
    def key(self) -> tuple:
        """Canonical identity: only the genes this family reads."""
        return (self.family,) + tuple(
            getattr(self, g) for g in ACTIVE_GENES[self.family])

    @property
    def uid(self) -> str:
        """Short stable hash of the canonical key, for naming and lineage."""
        h = hashlib.sha1(repr(self.key()).encode()).hexdigest()
        return h[:8]

    @property
    def label(self) -> str:
        s = "-" if self.sign < 0 else ""
        if self.family == "tsmom":
            body = f"tsmom({self.lookback},{self.scale},v{self.vol_window})"
        elif self.family == "xsmom":
            body = f"xsmom({self.lookback},q{self.quantile:g},s{self.skip})"
        else:
            body = f"bh(tv{self.target_vol:g},v{self.vol_window})"
        cap = "" if self.gross_cap == 1.0 else f"@{self.gross_cap:g}"
        return f"{s}{body}{cap}"

    def as_dict(self) -> dict[str, Any]:
        return {"family": self.family, "lookback": self.lookback,
                "scale": self.scale, "vol_window": self.vol_window,
                "quantile": self.quantile, "skip": self.skip,
                "target_vol": self.target_vol, "sign": self.sign,
                "gross_cap": self.gross_cap, "uid": self.uid,
                "label": self.label}

    @classmethod
    def from_dict(cls, d: dict) -> "Genome":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    # ---- expression ----------------------------------------------------
    def make(self, closes: pd.DataFrame) -> pd.DataFrame:
        """The weights this genome asks for, before the desk's own gross cap."""
        if self.family == "tsmom":
            sig = signals.tsmom(closes, lookback=self.lookback,
                                vol_window=self.vol_window, scale=self.scale)
        elif self.family == "xsmom":
            sig = signals.xsmom(closes, lookback=self.lookback,
                                quantile=self.quantile, skip=self.skip)
        elif self.family == "bh":
            sig = signals.vol_targeted_bh(closes, target_vol=self.target_vol,
                                          window=self.vol_window)
        else:
            raise ValueError(f"unknown family {self.family!r}")

        sig = sig * self.sign
        gross = sig.abs().sum(axis=1)
        scale = (self.gross_cap / gross).clip(upper=1.0)
        scale = scale.replace([np.inf, -np.inf], 1.0).fillna(1.0)
        return sig.mul(scale, axis=0)


def space_size() -> int:
    """How many distinct agents exist. The denominator of the whole exercise."""
    total = 0
    for fam in FAMILIES:
        n = 1
        for gene in ACTIVE_GENES[fam]:
            n *= len(GENE_SPACE[gene])
        total += n
    return total


# The published desk, as genomes. desk.STRATEGIES uses signals.tsmom/xsmom with
# these exact parameters, so a run seeded from here starts where FINDINGS 17
# left off instead of somewhere unrelated.
SEED_GENOMES: dict[str, Genome] = {
    "TREND":    Genome("tsmom", lookback=30, scale="vol"),
    "BREAKOUT": Genome("xsmom", lookback=30),
    "REVERSAL": Genome("xsmom", lookback=5, sign=-1),
    "SCALPING": Genome("tsmom", lookback=3, scale="vol"),
    "MACRO":    Genome("tsmom", lookback=90, scale="vol"),
    "PASSIVE":  Genome("bh", target_vol=0.20, vol_window=30),
}


def random_genome(rng: np.random.Generator) -> Genome:
    fam = str(rng.choice(FAMILIES))
    g = Genome(family=fam)
    for gene in ACTIVE_GENES[fam]:
        g = replace(g, **{gene: _pick(gene, rng)})
    return g


def _pick(gene: str, rng: np.random.Generator):
    opts = GENE_SPACE[gene]
    v = opts[int(rng.integers(len(opts)))]
    return v.item() if hasattr(v, "item") else v


def mutate(g: Genome, rng: np.random.Generator, rate: float = 0.34) -> Genome:
    """Change at least one active gene, sometimes the family itself.

    Guaranteeing one change matters: a mutation operator that can return its
    own parent makes the population look more diverse than it is, and the
    trial count is then an overstatement in the direction that flatters the
    result.
    """
    if rng.random() < 0.12:
        fam = str(rng.choice([f for f in FAMILIES if f != g.family]))
        g = replace(g, family=fam)
        return replace(g, **{gene: _pick(gene, rng)
                             for gene in ACTIVE_GENES[fam]
                             if rng.random() < 0.5 or gene == "lookback"})

    genes = list(ACTIVE_GENES[g.family])
    chosen = [x for x in genes if rng.random() < rate]
    if not chosen:
        chosen = [genes[int(rng.integers(len(genes)))]]
    out = g
    for gene in chosen:
        opts = [o for o in GENE_SPACE[gene] if o != getattr(g, gene)]
        if opts:
            v = opts[int(rng.integers(len(opts)))]
            out = replace(out, **{gene: v.item() if hasattr(v, "item") else v})
    return out


def crossover(a: Genome, b: Genome, rng: np.random.Generator) -> Genome:
    """Uniform crossover within a family; across families it is a coin flip.

    Two different families share almost no meaningful genes -- a tsmom scale
    means nothing to xsmom -- so crossing them is inheritance of the family
    from one parent and of whatever that family reads from either.
    """
    fam = a.family if rng.random() < 0.5 else b.family
    out = Genome(family=fam)
    for gene in ACTIVE_GENES[fam]:
        src = a if rng.random() < 0.5 else b
        out = replace(out, **{gene: getattr(src, gene)})
    return out


def distinct(genomes: Iterator[Genome]) -> list[Genome]:
    """Deduplicate on the canonical key, preserving order."""
    seen, out = set(), []
    for g in genomes:
        k = g.key()
        if k not in seen:
            seen.add(k)
            out.append(g)
    return out


# --- putting a genome to work on a real account -----------------------------

def as_spec(g: Genome, name: str | None = None, kind: str | None = None):
    """Turn a genome into something the desk can actually employ.

    `desk.AgentSpec` is the interface both supervisors take, so an evolved
    genome goes onto six real `paper.Account`s through exactly the same code
    path as the six hand-written strategies -- same 7bp round trip, same
    review cadence, same termination rules. That is the point: a Sharpe
    measured on frictionless returns is not a claim about a desk, and the only
    way to find out what the search really produced is to make it trade.

    The name is `EVO-<uid>` rather than the label, because the name becomes a
    filename in `livedesk.agent_path` and a column header, and `-xsmom(180,
    q0.4,s5)@0.5` is neither. The label travels in the blurb.

    Note that `make` caps gross exposure per row at `gross_cap` and
    `livedesk.run_live` then caps again at its own `MAX_GROSS`. That
    composition is deliberate -- the genome asks for an exposure and the desk
    refuses to exceed its own limit -- so a genome with `gross_cap` above the
    desk's limit is quietly held to the desk's.
    """
    from .desk import AgentSpec            # local: desk is the consumer here
    return AgentSpec(name or f"EVO-{g.uid}", kind or g.family,
                     g.make, f"evolved: {g.label}")


def as_specs(genomes, prefix: str = "EVO") -> list:
    """Employ a whole population, with names unique by construction.

    A mapping keeps its own keys as agent names, so `as_specs(SEED_GENOMES)`
    rebuilds the published desk under the published names and the evolved desk
    can be compared against it rather than against a relabelling of it. Any
    other iterable gets `<prefix>-<uid>`.

    Deduplicates on the canonical key first. Two genomes differing only in a
    gene their family ignores would otherwise collide on `uid` and silently
    share an account file -- the same bug class the canonical key exists to
    prevent, one layer down.
    """
    if isinstance(genomes, Mapping):
        out, seen = [], set()
        for name, g in genomes.items():
            k = g.key()
            if k in seen:
                continue
            seen.add(k)
            out.append(as_spec(g, name=name))
        return out
    return [as_spec(g, name=f"{prefix}-{g.uid}") for g in distinct(genomes)]
