"""Mechanical Elliott pattern scanning over ZigZag pivots.

The whole study rests on never counting waves by hand. Discretionary counting is
what makes Elliott untestable -- with enough alternate counts and degree
relabelling, any path can be fitted after the fact, which is the standard
academic objection (Aronson 2007). So counting here is a pure function of
(price series, zigzag threshold, rule variant), and every reported number is
swept across thresholds.

Two deliberate restrictions:

1. **Consecutive pivots only.** A pattern must occupy adjacent pivots at the
   chosen threshold. Allowing arbitrary subsequences would let the scanner hunt
   for whichever six pivots happen to satisfy the rules -- reintroducing exactly
   the "find a count that works" freedom we are trying to eliminate, and
   inflating the sample with overlapping fits.
2. **Wave degree comes from the threshold, not from nesting.** Rather than
   recursing into sub-waves, we re-run the whole scan at 2/3/5/8/12%. A claim
   that only survives at one threshold is a fit, not a finding.

The two rule variants are intentionally non-nested. `course` is *stricter* on
wave 3 (demands W3 >= W1) and *looser* on wave 4 (allows overlap into wave 1's
territory, which classical Elliott forbids outright). Neither implies the other,
so "do the documents' deviations help or hurt?" has a real, measurable answer.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd

from .pivots import HIGH, LOW, Pivot

UP, DOWN = 1, -1

CLASSIC = "classic"
COURSE_RULES = "course"
# Shape only: alternating pivots with each leg advancing, no Elliott rule applied.
# Needed because the rules truncate the very ratios we want to measure. Asking
# "how often is wave 3 the shortest?" on `classic` output is vacuous -- the rule
# forbids it by construction, so the answer is 0% by definition rather than by
# evidence. The same selection bias distorts every ratio distribution, so all
# descriptive statistics are measured on STRUCTURAL and only the rule-comparison
# tests use the two rule variants.
STRUCTURAL = "structural"
VARIANTS = (STRUCTURAL, CLASSIC, COURSE_RULES)

# Doc 1 classifies corrections purely by the depth of wave B. Classical Elliott
# classifies by the internal subdivision of wave A (zigzag 5-3-5, flat 3-3-5)
# and uses much higher B thresholds for a flat. The two disagree hardest around
# B = 0.618, which is where crypto retracements actually pile up -- so this is a
# load-bearing disagreement, not a pedantic one.
DOC_ZIGZAG_B = (0.3, 0.5)
DOC_FLAT_B = (0.6, 1.23)
CLASSIC_ZIGZAG_B = (0.382, 0.786)
CLASSIC_FLAT_B_MIN = 0.9


@dataclass(frozen=True)
class Impulse:
    """A five-wave sequence spanning six consecutive pivots."""

    direction: int
    idx: tuple[int, int, int, int, int, int]        # bar index of each pivot
    knowable: tuple[int, int, int, int, int, int]   # confirmation bar of each
    price: tuple[float, float, float, float, float, float]

    @property
    def w1_knowable_at(self) -> int:
        """When wave 1's end is confirmed -- the earliest a grid could deploy."""
        return self.knowable[1]

    @property
    def knowable_at(self) -> int:
        """When the whole pattern is confirmed. Never use this for entry timing."""
        return self.knowable[5]

    def _len(self, i: int, j: int) -> float:
        return abs(self.price[j] - self.price[i])

    @property
    def ratios(self) -> dict[str, float]:
        l1, l3, l5 = self._len(0, 1), self._len(2, 3), self._len(4, 5)
        return {
            "w2_retrace": self._len(1, 2) / l1 if l1 else float("nan"),
            "w3_ext": l3 / l1 if l1 else float("nan"),
            "w4_retrace": self._len(3, 4) / l3 if l3 else float("nan"),
            "w5_ext_of_w1": l5 / l1 if l1 else float("nan"),
            "w5_ext_of_w3": l5 / l3 if l3 else float("nan"),
            "len_w1": l1,
            "len_w3": l3,
            "len_w5": l5,
        }

    @property
    def w4_overlaps_w1(self) -> bool:
        """Did wave 4 enter wave 1's price territory? Classical Elliott forbids
        this outright; doc 1 permits it 'in crypto'. C5 measures how often it
        actually happens."""
        p1, p4 = self.price[1], self.price[4]
        return p4 <= p1 if self.direction == UP else p4 >= p1

    @property
    def w3_is_shortest(self) -> bool:
        l1, l3, l5 = self._len(0, 1), self._len(2, 3), self._len(4, 5)
        return l3 < l1 and l3 < l5


@dataclass(frozen=True)
class Correction:
    """An ABC sequence spanning four consecutive pivots."""

    direction: int  # DOWN = a correction of a prior advance
    idx: tuple[int, int, int, int]
    knowable: tuple[int, int, int, int]
    price: tuple[float, float, float, float]

    @property
    def a_knowable_at(self) -> int:
        """When wave A's end is confirmed -- the earliest a short grid deploys."""
        return self.knowable[1]

    @property
    def ratios(self) -> dict[str, float]:
        la = abs(self.price[1] - self.price[0])
        return {
            "b_retrace": abs(self.price[2] - self.price[1]) / la if la else float("nan"),
            "c_ext": abs(self.price[2] - self.price[3]) / la if la else float("nan"),
            "len_a": la,
        }

    def classify_doc(self) -> str:
        """Doc 1's rule: classify by wave B's depth alone."""
        b = self.ratios["b_retrace"]
        if DOC_ZIGZAG_B[0] <= b <= DOC_ZIGZAG_B[1]:
            return "zigzag"
        if DOC_FLAT_B[0] <= b <= DOC_FLAT_B[1]:
            return "flat"
        # Doc 1's ranges are not exhaustive: (0.5, 0.6) and anything above 1.23
        # fall through with no classification at all. Counting these is itself a
        # result -- the scheme is presented as covering every correction.
        return "unclassified"

    def classify_classic(self) -> str:
        b = self.ratios["b_retrace"]
        if CLASSIC_ZIGZAG_B[0] <= b <= CLASSIC_ZIGZAG_B[1]:
            return "zigzag"
        if b >= CLASSIC_FLAT_B_MIN:
            return "flat"
        return "unclassified"


def _shape_ok(seq: list[Pivot], direction: int) -> bool:
    """Alternating kinds with the right polarity for the given direction."""
    want = LOW if direction == UP else HIGH
    return all(p.kind == (want if i % 2 == 0 else -want) for i, p in enumerate(seq))


def _impulse_valid(p: list[float], direction: int, variant: str) -> bool:
    """Rule check on the six pivot prices, oriented so that `s` is 'progress'."""
    s = 1.0 if direction == UP else -1.0
    p0, p1, p2, p3, p4, p5 = [s * x for x in p]

    # Structural requirements common to any impulse: each leg advances, and
    # wave 3 carries beyond wave 1's end (otherwise it is not an impulse).
    if not (p1 > p0 and p2 < p1 and p3 > p1 and p4 < p3 and p5 > p4):
        return False

    l1, l3, l5 = p1 - p0, p3 - p2, p5 - p4

    if variant == STRUCTURAL:
        return True

    if p2 <= p0:  # rule 1, shared: wave 2 never retraces 100% of wave 1
        return False

    if variant == CLASSIC:
        if l3 < l1 and l3 < l5:      # wave 3 never the shortest
            return False
        if p4 <= p1:                 # wave 4 never enters wave 1's territory
            return False
    elif variant == COURSE_RULES:
        if l3 < l1:                  # "W3 >= W1", i.e. their 1.0-extension gate
            return False
        if p4 <= p2:                 # their weaker rule: only W2's low matters
            return False
    else:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")

    return True


def find_impulses(pivots: list[Pivot], variant: str = CLASSIC) -> list[Impulse]:
    """All valid five-wave sequences over consecutive pivots, both directions."""
    out: list[Impulse] = []
    for i in range(len(pivots) - 5):
        seq = pivots[i : i + 6]
        for direction in (UP, DOWN):
            if not _shape_ok(seq, direction):
                continue
            prices = [p.price for p in seq]
            if _impulse_valid(prices, direction, variant):
                out.append(
                    Impulse(
                        direction=direction,
                        idx=tuple(p.bar_idx for p in seq),
                        knowable=tuple(p.knowable_at for p in seq),
                        price=tuple(prices),
                    )
                )
    return out


def find_corrections(pivots: list[Pivot]) -> list[Correction]:
    """All ABC sequences over consecutive pivots.

    Deliberately unfiltered by rule: doc 1 asserts every correction is a zigzag
    or a flat, so the scanner must surface the ones that are neither rather than
    quietly discarding them.
    """
    out: list[Correction] = []
    for i in range(len(pivots) - 3):
        seq = pivots[i : i + 4]
        for direction in (DOWN, UP):
            # DOWN: start HIGH -> A low -> B high -> C low
            want = HIGH if direction == DOWN else LOW
            if not all(p.kind == (want if j % 2 == 0 else -want) for j, p in enumerate(seq)):
                continue
            s = -1.0 if direction == DOWN else 1.0
            p0, p1, p2, p3 = [s * p.price for p in seq]
            # In these sign-flipped coordinates a correction is A advancing, B
            # retracing, C advancing again -- so C's leg is `p3 > p2`, not
            # `p3 < p2`. Wave B is deliberately *not* capped at wave A's origin:
            # expanded flats exceed it, and doc 1 itself allows B out to 1.23.
            if not (p1 > p0 and p2 < p1 and p3 > p2):
                continue
            out.append(
                Correction(
                    direction=direction,
                    idx=tuple(p.bar_idx for p in seq),
                    knowable=tuple(p.knowable_at for p in seq),
                    price=tuple(p.price for p in seq),
                )
            )
    return out


def impulses_frame(impulses: list[Impulse]) -> pd.DataFrame:
    """Flatten to a table for the claim tests."""
    if not impulses:
        return pd.DataFrame()
    rows = []
    for im in impulses:
        row = {"direction": im.direction, "knowable_at": im.knowable_at,
               "w1_knowable_at": im.w1_knowable_at,
               "start_idx": im.idx[0], "end_idx": im.idx[5],
               "w4_overlaps_w1": im.w4_overlaps_w1,
               "w3_is_shortest": im.w3_is_shortest}
        row.update(im.ratios)
        rows.append(row)
    return pd.DataFrame(rows)


def corrections_frame(corrections: list[Correction]) -> pd.DataFrame:
    if not corrections:
        return pd.DataFrame()
    rows = []
    for c in corrections:
        row = {"direction": c.direction, "a_knowable_at": c.a_knowable_at,
               "start_idx": c.idx[0], "end_idx": c.idx[3],
               "class_doc": c.classify_doc(), "class_classic": c.classify_classic()}
        row.update(c.ratios)
        rows.append(row)
    return pd.DataFrame(rows)
