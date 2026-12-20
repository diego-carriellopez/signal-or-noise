# Findings: does this strategy have an edge?

Status as of 2026-12-18. Every number here was produced by a script in
`scripts/`, and every test was specified before its result was seen.

**Short answer: no edge has been established.** Two cross-asset
specifications were tested and both failed. The crypto result is positive
but not statistically significant and would need roughly eight more years
of live trading to confirm. This document records the negative results so
they are not re-discovered.

---

## 1. The starting question

The agent paper-trades 25 crypto perpetuals on a 30-day momentum signal.
Backtested 2024-2026 it returned 5.39%/yr at 11.04% vol — Sharpe 0.488
gross, but only **0.099 against cash**. The question was why, and whether
the method could do better elsewhere.

## 2. Diagnosis: three measured causes

`scripts/breadth_test.py`, and the diagnostics around it.

| cause | measurement |
|---|---|
| Not enough independent bets | 25 perps, average pairwise correlation **+0.546** → **1.77 effective bets** |
| Capital sitting idle | mean gross exposure **27.2%** — 73% of equity earning nothing, worth **+3.13%/yr** uncredited |
| Over-trading a slow signal | turnover **1,563%/yr** on a 30-day signal (~4.7 rebalances per half-life); fees were **48% of gross edge** |

It is **not** a disguised short-beta bet. Correlation to BTC −0.33, beta
−0.08, R² 11%. The BTC-neutral residual is **+7.04%/yr at 10.4% vol,
Sharpe 0.676** — the real result, such as it is.

### Holding count, not asset quality

Three universes, same signal:

| config | universe | holdings | ann return |
|---|---|---|---|
| A (live) | 45 | top 25 | 15.0% |
| B | 100 | top 25 | 10.6% |
| C | 100 | top 50 | **19.6%** |

B < A despite a 2.2x larger universe, while C > A. Widening the universe
without holding more names makes it *worse*; holding more names makes it
better. The driver is diversification, not finding better assets.
Hansen SPA p = 0.344 — not significant. **The live agent was deliberately
left on config A**, the weakest of the three, rather than switched to the
best-performing backtest.

## 3. The two fixes that worked

`scripts/fixes_test.py`. A 2x2, both fixes pre-specified.

| config | ann | vol | Sharpe | vs cash | maxDD | fees | interest |
|---|---|---|---|---|---|---|---|
| baseline | 5.39% | 11.04% | 0.488 | 0.099 | −12.0% | 360.83 | 0 |
| interest only | 8.52% | 11.05% | 0.772 | 0.382 | −10.9% | 377.46 | 1009.04 |
| band only | 5.47% | 10.96% | 0.499 | 0.106 | −11.8% | 335.32 | 0 |
| **both** | **8.60%** | 10.96% | **0.785** | **0.393** | −10.7% | 350.71 | 1012.00 |

Deflated Sharpe rose 0.074 → **0.174**. Better, still far from significant.

Nearly all the gain is the cash interest — an **accounting correction**,
not alpha. It credits return that was always being earned and never
booked. It does not make the signal better.

**A prediction I got wrong:** I estimated the rebalance band would add
+0.93%/yr. It added **+0.08%/yr**, about 10x less. The band cut fill
*count* by 64% (20,969 → 7,610) but fees only 7%, because fees are
notional-weighted and the band suppresses many small fills while leaving
the large ones. I had conflated turnover reduction with fee reduction.

## 4. Cross-asset test 1: the 30-day spec — FAIL

`scripts/crossasset_test.py`. 23 ETFs across 8 asset classes via Tiingo
(adjusted prices), 2005-2026. Parameters carried over from crypto
**unchanged**, on purpose, for a clean out-of-sample read.

**The breadth thesis was confirmed:**

| universe | n | avg corr | effective bets |
|---|---|---|---|
| cross-asset ETFs 2008-2026 | 23 | +0.186 | **4.51** |
| cross-asset ETFs 2024-2026 | 23 | +0.234 | 3.75 |
| crypto perps 2024-2026 | 25 | +0.546 | 1.77 |

2.5x the independent bets. Rates vs US equity correlate −0.25; FX
0.00-0.11. Real diversification.

**The signal was not:**

```
cross-asset momentum 30d   ann -1.21%  vol 3.7%  Sharpe -0.33  maxDD -32.0%
  in-sample     2005-2015  ann -1.15%  Sharpe -0.31
  out-of-sample 2016-2026  ann -1.26%  Sharpe -0.34
DSR 0.000 (full and OOS);  Hansen SPA vs SPY p = 0.465
```

Losing in both decades with the same sign and magnitude. That stability is
the tell: a signal pointing the wrong way, not noise.

**Diagnosis:** 30 days is the crypto horizon. In traditional assets ~1
month is the *reversal* horizon; momentum lives at ~12 months.

## 5. Cross-asset test 2: the 12-month spec — FAIL

`scripts/crossasset_12m_test.py`. Pre-registered, with the decision rule
written into the script before the run. Exactly one parameter changed:
lookback 30 → 252 trading days, the Moskowitz-Ooi-Pedersen (2012)
specification already cited by this project.

**The horizon diagnosis was right — the sign flipped:**

```
30-day  spec   ann -1.21%  Sharpe -0.33
12-month spec  ann +1.19%  Sharpe +0.33
```

A 2.4pp swing from changing nothing else. Short-term reversal at ~1 month
and momentum at ~12 months are both genuinely present.

**It failed every criterion anyway:**

| pre-registered criterion | result | |
|---|---|---|
| 1. OOS (2016-2026) Sharpe vs cash > 0 | −0.92 | FAIL |
| 2. OOS Deflated Sharpe ≥ 0.95 | 0.091 | FAIL |
| 3. Hansen SPA vs 60/40, p < 0.05 | 0.476 | FAIL |

1.19%/yr while T-bills pay 4.3%. 60/40 SPY/IEF returns 8.55% at Sharpe
0.77. In-sample 2006-2015 +1.38%, OOS 2016-2026 +1.01%.

Both escape routes checked and closed:

- **Idle cash** earned the crypto agent +3.13%/yr but does **not**
  transfer: mean gross exposure here is **95.2%** (median 100%). There is
  no idle cash — the 3.6% vol is long/short netting across uncorrelated
  assets. The fix adds +0.20%/yr. *My assumption that it would transfer
  was wrong.*
- **Leverage** cannot rescue a below-cash return. At 3.0x (to 60/40-like
  11% vol) the book borrows 1.89x at 5.3% = 10.01%/yr against a 3.60%
  gross return: **net −6.41%/yr**. At 5.2x, −14.93%/yr.

Per the pre-registered rule, **no third horizon was tested.**

## 6. Why this is hard, in one number

Detecting a Sharpe of *S* at p < 0.05 needs roughly `(1.96/S)²` years:

| | Sharpe | years of data needed |
|---|---|---|
| cross-asset 12-month | 0.33 | **35** |
| crypto, BTC-neutral residual | 0.676 | **8.4** |
| 60/40 SPY/IEF | 0.77 | 6.5 |

This is why 21 years of ETF history still returned DSR 0.09, and why the
crypto result never reached significance on 3 years. The edges are not
absent so much as too small to establish from available history. Any
procedure that *does* produce significance on this much data is almost
certainly overfitting.

## 7. What stands

**Established:**
- Effective breadth is 2.5x better in cross-asset than in crypto perps (4.51 vs 1.77).
- Performance is driven by holding count, not asset selection (B < A < C).
- 30-day momentum loses money on traditional assets, consistently, in both decades.
- 12-month momentum makes money on them but less than cash, and cannot be levered into relevance.
- Crediting interest on idle cash is worth +3.13%/yr to the crypto agent — accounting, not alpha.

- 30-day momentum loses on traditional assets; 12-month gains less than cash.
- Of six published macro claims, **none** survives correction for the number of
  tests run (section 8). Most have the sign their authors published; H1 and H2
  reverse after their samples end.
- Demographic signals cannot be validated on available history at all: the
  signal autocorrelates at +0.992, giving ~0.3 independent observations from 74
  years.

**Not established:**
- That the crypto agent has any edge. DSR 0.174, SPA p = 0.344.
- That any configuration here beats 60/40 on risk-adjusted terms.
- That any of the six published macro claims is currently tradeable.

**Not attempted, deliberately:** no order-submission path, no API
credentials, no live money. Simulation only.

## 8. Testing other people's published claims

Added 2026-12-18. Scripts: `claim_registry.py` (runs all of it),
`macro_claims.py`, `energy_claim.py`, `demographics_claim.py`.
Harness: `signal_or_noise/audit.py`.

Our own signal research failed (sections 4-5), so the audit was pointed at
published claims instead. That is the one setting where "out of sample" is
literally true: the hypothesis, its direction and its horizon were fixed in
print by someone else, on a sample ending before ours begins. We cannot fit to
it even by accident.

Six claims, each declared with direction, horizons and primary horizon before
any number was computed:

| | claim | source | direction |
|---|---|---|---|
| H1 | credit expansion → lower equity returns | Baron & Xiong (2017), QJE | negative |
| H2 | credit impulse → higher returns | Biggs-Mayer-Pick / Keen | positive |
| H3a | rising energy cost → weaker market | Gave / Gavekal | negative |
| H3b | energy shock → producers beat consumers | Gave / Gavekal | positive |
| H4far | 5-10y demand growth → industry returns | DellaVigna & Pollet (2007), AER | positive |
| H4near | 0-5y demand growth → no effect | DellaVigna & Pollet (2007), AER | null |

### Result: 0 of 13 tests survive correction

Every p-value from every claim and horizon went through Benjamini-Hochberg as
one family. Nothing is significant. The closest is the energy claim at
6 months: raw p 0.035, adjusted **0.151**.

| claim | horizon | n | ann | t_NW | p | p adj |
|---|---|---|---|---|---|---|
| H1 | 4q | 266 | +0.64% | +0.89 | 0.376 | 0.488 |
| H1 | 8q | 262 | +1.18% | +1.89 | 0.068 | 0.177 |
| H1 | 12q | 258 | +1.21% | +2.03 | 0.046 | 0.151 |
| H2 | 1q | 276 | −0.10% | −0.14 | 0.887 | 0.887 |
| H2 | 4q | 273 | +0.65% | +1.50 | 0.132 | 0.285 |
| H3a | 6m | 902 | +4.37% | +2.09 | 0.035 | **0.151** |
| H3a | 12m | 897 | +3.20% | +1.95 | 0.044 | 0.151 |
| H3a | 24m | 885 | +2.43% | +2.02 | 0.043 | 0.151 |
| H3b | 6m | 902 | +2.42% | +1.11 | 0.259 | 0.421 |
| H3b | 12m | 897 | +0.56% | +0.33 | 0.742 | 0.803 |
| H3b | 24m | 885 | −1.55% | −1.36 | 0.174 | 0.324 |
| H4far | 1y | 74 | −0.46% | −0.73 | 0.487 | 0.576 |
| H4near | 1y | 74 | −0.70% | −1.05 | 0.316 | 0.456 |

Most published signs do hold on the full sample — H1, H2 and H3a all point the
way their authors said. None is strong enough to survive the number of tests
run, and H1 and H2 both **reverse** after their authors' samples end, which is
what McLean & Pontiff (2016) predict.

### Three bugs this found, all silent, all in my own code

Every one produced plausible-looking output while being wrong.

1. **`rank(pct=True) - 0.5` is not market-neutral.** pandas' pct ranks average
   `(n+1)/2n`, not 0.5, so this leaves a constant net long — average net
   exposure **+0.368**, worth about **+2.6%/yr** of plain equity beta on
   price-only indices. That was very nearly the whole of a reported H1 "PASS".
2. **Weights built as `-direction × rank`** are long the *losing* side of a
   negative claim, inverting every verdict while the magnitudes stay sensible.
3. **Newey-West lags and bootstrap blocks fixed at 4 and 8** regardless of
   horizon. For a 12-month overlapping return both are far too short. On the
   energy claim this was the difference between t 2.51 / p 0.031 and
   t 1.95 / p 0.054 — between PASS and FAIL. `claims.lags_for()` now scales
   with the horizon.

The first two were caught only by running a robustness battery on a result I
wanted to believe. `tests/test_macro_claims.py` now asserts on the **weights**
rather than the returns, because the net-long bug moved synthetic returns by
only +0.3% — inside any non-flaky tolerance — while costing +2.6%/yr on real
data.

### Point-in-time discipline

FRED serves latest-revised values; backtesting macro on those is severe
lookahead bias. Publication lags are **measured** from ALFRED vintages, stable
to within a day across three vintages a decade apart:

| series | measured lag |
|---|---|
| TOTBKCR, weekly US bank credit | 13-14 days |
| OECD share prices | 60 days |
| CPI | 60 days |
| US GDP | 180 days |
| BIS credit to GDP | **273 days** |

The lag is per-series, not per-frequency. Assuming one lag for all quarterly
data — which this code did first — handed the credit signal a free quarter of
lookahead. H1 survives lags of 4 and 6 quarters as well as the measured 3.

### Why the energy result is interesting but not an edge

H3a is the only claim that came close, and its conditional means are
economically coherent:

```
oil falling hard (z < -1)   next 12m market  +13.23%
normal (-1 < z < 1)                           +8.62%
oil rising hard (z > 1)                        +1.98%
```

Monotonic, and in the direction Gave claims. But the **1970s — the decade of
both great oil shocks, and the entire empirical basis of the energy thesis — is
negative** (t = −0.82). The effect comes from the 1980s and the 2020s; five of
eight decades are noise. Adjusted p is 0.151.

Separately, H3b shows why "energy producers do well when energy is expensive"
is true and worthless. Contemporaneously the relation is there; *predictively*
it is +0.56%/yr with t 0.33. Oil firms earn more when oil costs more and
reprice that month. There is no forecast in it, so there is no edge.

### Why demography cannot be settled here at all

The demographic signal autocorrelates at **+0.992** year on year. Those 74
annual observations carry roughly **0.3** independent ones. We have observed
essentially one demographic epoch — the baby boom aging through — so even a
significant result would not generalise, because there is only one of them to
look at.

Two further honest limits on H4: industry age bands here are a coarse proxy for
DellaVigna & Pollet's CEX spending profiles, so a null may be the proxy's
fault; and Toys, their own lead example, is **excluded** because children aged
0-14 in ten years are not yet born and cannot be forecast honestly from
already-born people. Their predicted *near*-horizon null does hold (p 0.316).

### What this says about the product

The harness is the asset, and today is the evidence for it: it produced two
confident PASSes and destroyed both — one by finding a net-long leak in its own
portfolio construction, one by correcting its own standard errors. A tool that
only ever confirms is worthless. This one caught its author three times in a
day, which is the only reason to trust the negatives it reports.

## 9. Building the missing layers

Added 2026-12-18. A trading system has about seven layers and this project had
built two of them -- data and research -- plus a sketch of a signal. The layers
that turn a validated idea into money (portfolio construction, execution, risk)
were missing entirely, which is the standard retail shape and backwards from
how professionals allocate effort.

| layer | module | script | result |
|---|---|---|---|
| 6 risk | `risk.py` | `risk_check.py` | works, provably non-binding |
| 5 execution | `execution.py` | `capacity_test.py` | capacity ~$10-30m |
| 4 construction | `construct.py` | `construct_test.py` | **no improvement** |

### Layer 6: limits and a kill switch

Position, gross and net caps, a bad-mark filter, and two halt triggers
(cumulative drawdown from a high-water mark, and a single-tick loss). The halt
persists in the account file and clears only via `--resume-trading`.

The design requirement was that it be a circuit breaker, not a control input: if
it reshapes the book, the forward track record silently becomes a record of a
different strategy. `risk_check.py` replays all 1,065 days and exits non-zero if
any limit ever binds. It ends at **12,626.74, matching the live account
exactly**, so the layer provably does not change the strategy.

It caught my own calibration first. I set `max_position` to 0.15 reasoning that
25 equal names are 4% each. The book is **conviction-weighted**: mean |weight|
is 0.0109 but a single name reached **0.1655** -- fifteen times the average, and
15.3% of equity in TRXUSDT in October 2026.

### Layer 5: what a trade costs, and capacity

Flat costs make a strategy look identical at every size, hiding the question
that decides whether it is a hobby or a business. Cost is now
`fee + half-spread + eta * sigma * sqrt(Q/ADV)`.

**Corwin & Schultz (2012) was implemented and rejected.** It is the standard way
to get a spread from daily high/low, and it returned a 34.6bp half-spread for
BTCUSDT perpetuals, where the true spread is well under 1bp. A spread is a
property of the order book, so a correct estimator is invariant to sampling
frequency. This one is not:

```
4h bars 15.78 bp      daily 42.51 bp      weekly 124.26 bp
```

It scales as sqrt(interval) -- it is measuring volatility. Replaced with the
**measured tick size**, a hard floor on the spread and an observation rather
than an inference: median 1.14bp half-spread, 0.017bp on BTCUSDT to 8.4bp on
ATOMUSDT.

Capacity, from gross +10.02%/yr before execution cost:

| AUM | eta=0.5 | eta=1.0 | eta=1.5 | max participation |
|---|---|---|---|---|
| $10,000 | +8.50% | +8.43% | +8.35% | 0.006% |
| $1,000,000 | +7.84% | +7.10% | +6.36% | 0.608% |
| $10,000,000 | +6.24% | +3.91% | +1.57% | 6.08% |
| $30,000,000 | +4.53% | +0.49% | −3.55% | 18.25% |
| $100,000,000 | +1.19% | −6.19% | −13.57% | 60.83% |

Break-even at eta=1 is about **$34m**, and the 10%-of-volume participation cap
first binds at $30m. This is the capacity of an edge that is not statistically
established -- it bounds an opportunity, it does not demonstrate one.

### Layer 4: correlation-aware sizing does NOT help — and why

The pre-registered hypothesis came from the fundamental law, `IR = IC x
sqrt(breadth)`, and from a figure this project had already measured: 25
perpetuals correlating at +0.546 carry an effective breadth of 1.77. Raising
breadth should raise IR with no change to the signal.

It does not. At the live book's actual gross exposure of 0.274:

| method | ann | vol | Sharpe | eff. bets | turnover |
|---|---|---|---|---|---|
| inverse_vol (baseline) | +11.05% | 15.4% | **+0.72** | 2.20 | 2,114% |
| risk_parity (primary) | +10.10% | 15.1% | +0.67 | 2.17 | 2,411% |
| min_variance | −0.24% | 5.2% | −0.05 | **9.23** | 4,486% |

risk_parity fails all four pre-registered criteria. Nothing survives BH-FDR
across the six tests.

**min_variance is the informative one.** It raises effective bets from 2.20 to
**9.23** -- a genuine four-fold improvement in diversification -- and returns
**−0.24%/yr**. You can buy breadth here, and the price is the entire return.

That refines the reasoning this project has leaned on since the breadth test:
`IR = IC x sqrt(breadth)` assumes **IC stays constant as breadth rises**. In
this book it does not. The edge and the common risk factor live in the same
directions, so diversifying away the factor diversifies away the signal. The
earlier breadth result (B < A < C, section 2) showed that holding *more names*
helps; it did not show that *reweighting the same names* toward diversification
helps, and those are different claims. I had been treating them as one.

### A fourth metric bug, same shape as the others

`effective_bets` first measured `1/sum(p_i^2)` over asset risk contributions.
That is weight concentration, not diversification: it returns n whenever
contributions are equal, however correlated the assets. It scored the 25-name
crypto book at **16.0 bets** against a true figure near 1.8, and flattered risk
parity by construction, since equalising contributions is exactly what risk
parity does. Replaced with Meucci's (2009) entropy over principal portfolios,
which returns ~4 for four independent assets and ~1 for four identical ones.

Had I not checked it against the 1.77 already in this document, the layer-4
result would have read as a breadth improvement from 16.0 to 15.8 and meant
nothing at all.

## 10. The honest position

> **CORRECTED -- see §15.** The power figure quoted below is wrong in the
> direction that flatters this section. "About 0.65" was the 50%-power
> number described as if it were the ordinary one; at the 80% power used
> everywhere else it is 0.83. The battery also applied Bonferroni where BH
> was run, understating its own power 2.5-3.3x, and inherits §11's cash-rate
> error. §15's restated conclusion is close to the opposite of this one: the
> timing strategies failed on samples that did have real power.

No tradeable edge has been demonstrated — not in our own signals, and not in
six claims published by other people. Each additional re-cut of the same
history degrades the statistics rather than improving them, and the table in §6
shows why.

**Do not read that as "no edge exists."** §13 measures what this battery could
have detected: across the family of 32 tests it could only resolve a Sharpe of
about 0.65, and almost nothing in public markets sustains that. Returning zero
was the expected outcome whether or not ordinary-sized edges were present. The
testing bounds how much we could have been fooled. It does not bound how much
we missed.

Two things in this project do have value, and neither is the signal:

1. **The live paper agent generates genuinely new evidence.** It runs
   daily and is true out-of-sample, not a re-cut of examined history. It
   is slow, and §6 says how slow, but it is the only honest evidence
   generator here.
2. **The audit machinery is the strong part** — pre-registration,
   Deflated Sharpe, PBO/CSCV, Hansen SPA, block-bootstrap surrogates,
   walk-forward, BH-FDR across the whole test family — wired together
   correctly, applied before results were known, and demonstrably willing to
   return FAIL. It killed two of its own hypotheses, then six of other
   people's, and caught three silent bugs in its own portfolio construction
   and standard errors (§8). That last part is the real evidence: a tool that
   only ever confirms is worthless.

## 11. Zero-timing allocations: the control group we never ran

> **CORRECTED — see §15.** The Sharpe(rf) and years-to-confirm figures in
> this section use a constant 4.3% cash rate against a sample whose realized
> rate was 1.675%. All six allocations are in fact statistically significant
> and all six have enough history. The closing claim that none can be
> confirmed is false.


Added 2026-12-18. Script: `scripts/allocation_test.py`. Visual summary:
`docs/bigpicture.html`.

Every strategy in sections 4, 5 and 8 tries to TIME something. All failed. The
control group was missing: what does an allocation that never looks at a return
do over the same period? Six candidates, month-end rebalance, 7bp per unit
turned, 2006-02 to 2026-12.

```
                                 ann    vol  Sharpe  Sh(rf)   maxDD  turn/yr
D1 SPY buy & hold             11.95%  19.3%    0.62    0.40  -55.2%       5%
D2 60/40 SPY/IEF               8.50%  11.1%    0.77    0.38  -31.4%       5%
D3 equal-weight 5 classes      6.74%  11.2%    0.60    0.22  -36.5%       5%
D4 inverse-vol 5 classes       4.88%   7.3%    0.67    0.08  -21.5%      33%
D5 equal-risk 5 classes        4.54%   6.7%    0.68    0.04  -17.6%      46%
D6 dual momentum 60/40         7.42%   9.3%    0.80    0.34  -19.9%      74%
```

**0 of 5 beat 60/40 on all four pre-registered criteria. 0 survive BH-FDR.**
D6 has the best raw Sharpe (0.80 vs 0.77) but SPA p = 0.762 — indistinguishable
from the benchmark. D1 is the only candidate with a raw SPA p below 0.05
(0.014), because SPA tests mean outperformance and SPY returns 11.95% against
60/40's 8.50%; it fails criterion 2 on Sharpe and does not survive BH
(p_adj 0.070).

**The spread is the result.** Six arbitrary diversified mixes span 0.60 to 0.80
Sharpe — a range of 0.20. The choice among them is worth less than the noise in
estimating any one of them. The decision that matters is whether to diversify
at all, not how.

### Risk parity replicates the layer-4 finding in a different universe

D4 and D5 cut volatility to 7.3% and 6.7% and return 0.08 and 0.04 over cash.
They convert essentially the entire excess return into a smoother line. This is
the same trade minimum-variance made inside the crypto book (§9): breadth is
purchasable, and its price is the edge. That it reproduces across two unrelated
asset universes makes it the most general thing this project has found.

### Levered risk parity: the published form, and why it cannot work here

Unlevered inverse-vol is a strawman — All Weather levers a low-vol mix to
equity-like risk. Tested with the broker rate (5.3%) in it:

```
 leverage  target vol  gross ann  borrow cost  net ann  Sharpe  maxDD   SPA p
     1.0x        7.3%      4.88%        0.00%    4.88%    0.67  -21.5%  0.486
     1.5x       11.0%      7.32%        2.65%    4.67%    0.43  -31.8%  0.485
     2.0x       14.6%      9.76%        5.30%    4.46%    0.30  -41.4%  0.500
     2.6x       19.0%     12.69%        8.48%    4.21%    0.22  -51.5%  0.945
     3.0x       21.9%     14.64%       10.60%    4.04%    0.18  -57.5%  0.919
```

At equity-like volatility it returns 4.21% with a 51.5% drawdown — worse than
60/40 on every axis. The reason is arithmetic, not empirical: **Sharpe is
invariant to leverage before financing cost, so paying to borrow can only
lower it.** Levering is monotonically destructive at any retail borrowing rate.

The conclusion is about who can run the strategy, not whether it works:
**All Weather is a cheap-financing strategy, not an asset-allocation strategy.**
Its edge is institutional access to leverage near the risk-free rate — repo,
futures, swap. The weights are not the secret and are not worth copying without
the financing.

**Refined in §14:** cheap financing turns out to be necessary and *not*
sufficient. Sharpe is invariant to leverage before cost, so the ceiling is the
unlevered sleeve's own Sharpe — 0.667 here, below 60/40's 0.771 — and even free
money leaves it short. The claim additionally requires an unlevered Sharpe above
the benchmark, which this five-sleeve version does not have.

### The constraint that governs everything

Not one strategy tested, including the 60/40 benchmark, has enough history to
be confirmed at p < 0.05 by the §6 arithmetic:

```
SPY buy & hold          Sharpe(rf) 0.40      24.4 yr needed   20.8 available
60/40 SPY/IEF                      0.38      26.7 yr          20.8
dual momentum 60/40                0.34      34.0 yr          20.8
equal-weight 5 classes             0.22      80.9 yr          20.8
inverse-vol 5 classes              0.08     617.6 yr          20.8
equal-risk 5 classes               0.04   3,091.9 yr          20.8
```

This is the whole problem in one table. Real premia are small, and small premia
need more history than exists. Any procedure returning significance on 20 years
is finding something that is not there.

## 12. Market making: scoped, and stopped

> **PARTIALLY CORRECTED — see §15.** The STOP verdict stands and is
> stronger than claimed. The reasoning does not: the effective-spread
> measure is a tautology, the headline is equal-weighted per print and
> reverses sign under dollar weighting, the queue proxy is invalid, and
> `bookTicker` does exist for 2023-2024 dates.


Added 2026-12-18. Module: `signal_or_noise/micro.py`. Script:
`scripts/microstructure_scope.py`.

Sections 4, 5, 8 and 11 all tested PREDICTION and all failed. Market making is a
different category: you forecast nothing, you sell liquidity and are paid a
spread for inventory risk. It is also the one category an individual is
sometimes said to be able to reach, so it was worth measuring rather than
assuming.

### The data turned out to be better than expected

The archive publishes no `bookTicker` for USD-M futures, so there is no quoted
best bid/ask history. But `aggTrades` carries `is_buyer_maker`, which is the
**true side** of every print: true means the trade printed at the bid, false at
the ask. So the touch reconstructs from trades alone, and every print is a fill
some maker actually received. That is a better position than the usual academic
one, where the sign has to be guessed with a Lee-Ready rule.

### The decomposition, nine symbols spanning the agent's own book

```
   symbol   net avg  net small  net large  adv small  adv large   verdict
  BTCUSDT    -2.581     -2.678     -2.507      0.910      0.714   no
  ETHUSDT    -2.541     -2.560     -2.554      0.821      0.847   no
 DOGEUSDT    -1.590     -1.306     -2.432      0.009      1.266   no
 LINKUSDT    -2.431     -1.786     -2.871      0.475      1.818   no
  BATUSDT    -2.154     -1.350     -2.980      0.859      3.288   no
 ATOMUSDT    +1.206     +1.606     -0.155     -0.097      1.948   front-of-queue only
 IOSTUSDT    -1.701     -0.805     -2.649      0.066      2.918   no
 KAVAUSDT    -1.466     -1.251     -2.118      0.142      1.792   no
  ZILUSDT    -0.415     +0.284     -1.293      0.886      3.364   no
```

Basis points per fill, 10s mark-out, 2.0bp maker fee (Binance USD-M, VIP 0).

**Criterion 1 passed on 1 of 9 symbols. Criterion 2 passed on 0 of 9.** Exactly
the outcome stated before the run.

### Two regimes, and neither is ours

**Where the spread is competitive it is already below adverse selection.**
BTCUSDT quotes a 0.20bp spread and the mid moves 0.68bp against the maker
within a second -- negative *before* fees. Real liquidity providers have
competed the spread down to the point where it no longer covers the cost of
providing it to anyone slower than they are.

**Where the spread is wide, it is wide because of the tick floor.** ATOMUSDT's
apparent 7.04bp spread is *one tick*: its minimum increment is 0.001 on a $1.42
price, and the book sits at exactly one tick 52-94% of the time depending on
the day. Nobody can quote inside it. Fills are therefore allocated by **queue
position**, not by price.

### The test that settles it

Per-fill economics do not improve with queue share -- a maker who gets 1% of
prints earns the same per fill as one who gets 100%. What changes is **which**
fills you get. A maker at the front of the queue is filled by the next print of
any size; a maker at the back is filled only once the queue ahead drains, which
takes a large aggressive order. So splitting by the size of the aggressive
order separates front-of-queue economics from back-of-queue ones:

```
ATOMUSDT, by size of the aggressive order (10s horizon)
  bucket    fills   median $   eff bp   adv bp  real bp   net bp
smallest    8,483          1    3.509   -0.097    3.606    1.606
     2nd    8,458          4    3.527   -0.081    3.608    1.608
  middle    8,470          9    3.557    0.070    3.487    1.487
     4th    8,470         27    3.561    0.076    3.485    1.485
 largest    8,470        312    3.794    1.948    1.845   -0.155
```

Adverse selection rises 20-fold from the smallest prints to the largest, and
the sign of the business flips with it. Checked on four ATOM days spanning
seven months:

```
     date   1-tick share   adv small -> large     net front -> back
2026-05-14          83.2%     0.164 ->  3.072     +0.285 -> -2.144
2026-08-21          82.5%     0.163 ->  3.534     +1.042 -> -1.679
2026-11-03          94.0%    -0.097 ->  1.948     +1.606 -> -0.155
2026-11-27          89.9%     0.006 ->  3.402     +2.046 -> -0.971
```

**Front-of-queue is positive on every day. Back-of-queue is negative on every
day.** The sign of the entire business is set by queue position and nothing
else -- no signal, no model, no parameter.

BTCUSDT is the control and shows no gradient at all (0.910 -> 0.714, i.e.
0.8x), because its book is not tick-constrained: a 15-tick spread leaves room
to compete on price instead of on time.

### Verdict: STOP

Market making here is a **latency rent**. The edge is real, it is measurable,
and it belongs entirely to whoever reaches the front of the queue -- which is
decided by colocation and microsecond cancel loops, not by research. A
Raspberry Pi on a home connection is structurally on the wrong side of it.

This is not "hard." It is unavailable, for a reason that took one day of free
data to measure and does not need more history to confirm: it is a claim about
market structure, not about a return distribution. That makes it the cheapest
negative result in this project and the only one that did not need years of
data to establish.

**What would change the answer** -- all of them outside what this project is:
co-located hardware with an exchange cross-connect; a maker-rebate tier
(Binance VIP 9 pays makers, which alone moves every line above by 2bp); or a
venue whose tick is coarse *and* whose queue is short, which means a venue too
small to matter.

## 13. What these tests could NOT have seen

> **CORRECTED — see §15.** This section over-corrects. It applies
> Bonferroni where BH was run (understating power 2.5-3.3x), leads with a
> 50%-power figure described as "reliably", and inherits the cash-rate
> error from §11.


Added 2026-12-18. Script: `scripts/power_check.py`.

Section 10 says "no tradeable edge has been demonstrated." That is accurate and
it is routinely misread — including by the person who wrote it — as "no
tradeable edge exists." The two are not the same, and the gap between them is
statistical power.

Every tool in this project controls the **false positive** rate.
Pre-registration stops the hypothesis moving; Deflated Sharpe prices the number
of trials; Hansen SPA prices the search; BH-FDR prices the family. Not one of
them says anything about the **false negative** rate, and a test too weak to
resolve an effect reports its absence exactly as confidently as a test that
looked properly and found nothing.

### Power of the battery that returned 0 of 32

```
 true Sharpe   ETF 20.8yr   crypto 2.9yr   ETF, 32 tests
         0.2        23.2%           9.6%            2.1%
         0.3        39.1%          12.8%            5.6%
         0.4        56.6%          16.8%           13.0%
         0.5        73.7%          21.4%           25.0%
         0.7        93.9%          32.5%           59.4%
         1.0        99.8%          52.3%           94.6%
```

Smallest Sharpe with an even chance of being seen: **0.36** on one test,
**0.65** across the family of 32, and **0.97** for the crypto agent's 2.9-year
window. At the 80% power a study would normally be designed for, those become
0.55, 0.83 and 1.46.

Almost nothing in public markets sustains a Sharpe of 0.65.

### What 0 of 32 is consistent with

If **every** hypothesis tested had been real, at a plausible size:

```
Sharpe 0.38  a 60/40-sized edge
    detected 11.1% of the time -> 3.5 of 32 expected hits
    P(observing zero anyway) = 2.3%

Sharpe 0.25  a published anomaly after McLean-Pontiff decay
    detected  3.5% of the time -> 1.1 of 32 expected hits
    P(observing zero anyway) = 32.2%

Sharpe 0.15  a small persistent premium
    detected  1.2% of the time -> 0.4 of 32 expected hits
    P(observing zero anyway) = 68.9%
```

Observing zero is unsurprising under the second and third rows. The result is
consistent **both** with no edge existing and with ordinary-sized edges
existing that this battery could not resolve. It does not distinguish them.

### The correction this forces

These results bound **how much we could have been fooled**. They do not bound
**how much we missed**, and nothing in this project measures that. Any sentence
in sections 1–12 that reads as "nothing works" overstates what was shown; the
supported claim is narrower and is this:

> On the specific samples used, no tested hypothesis produced an effect large
> enough to survive correction for the number of tests run. Given the power
> above, that was the expected outcome whether or not real effects of ordinary
> size were present.

### Two conclusions this does NOT weaken

Not every result here is a power-limited null.

- **Section 12 (market making) is structural, not statistical.** A one-tick
  spread is an observation about the exchange's tick schedule, and the
  front-to-back queue gradient is a 20-fold difference measured on every day
  tested. Neither is a marginal p-value. The limits there are different and
  narrower: one venue, one fee tier, nine symbols.
- **The five bugs the audit caught were real**, four of which would have
  produced a false positive. That is a claim about this code, not about
  markets, and power does not bear on it.

## 14. What capital changes, and what it cannot buy

> **MARKET-MAKING SECTION WITHDRAWN — see §15.** The fee-tier table and
> the "confidence arrives before lunch" claim rest on an equal-weighted
> per-print statistic that reverses sign under dollar weighting. The
> levered-risk-parity subsection is unaffected by that error but inherits
> the cash-rate error from §11.


Added 2026-12-18. Script: `scripts/scale_check.py`.

Sections 11, 12 and 13 all reached FAIL or STOP at retail scale. Some of those
verdicts are about the strategies and some are about the account, and the two
need separating. Break-evens rather than assumed inputs throughout, because fee
tiers and financing spreads are negotiated and not reliably published.

### Market making flips on the fee tier alone

The break-even maker fee is just the realized half-spread:

```
   symbol  front-of-queue  back-of-queue   2.0bp  0.0bp  -0.5bp
  BTCUSDT        -0.678bp       -0.507bp      no     no      no
  ETHUSDT        -0.560bp       -0.554bp      no     no      no
 DOGEUSDT         0.694bp       -0.432bp      no     no     yes
 LINKUSDT         0.214bp       -0.871bp      no     no      no
  BATUSDT         0.650bp       -0.980bp      no     no      no
 ATOMUSDT         3.606bp        1.845bp      no    yes     yes
 IOSTUSDT         1.195bp       -0.649bp      no     no      no
 KAVAUSDT         0.749bp       -0.118bp      no     no     yes
  ZILUSDT         2.284bp        0.707bp      no    yes     yes
```

**0 of 9 viable at the retail 2.0bp fee → 2 of 9 at zero → 4 of 9 with a 0.5bp
rebate**, from the back of the queue. From the front, which is what colocation
buys, a 0.5bp rebate makes **7 of 9** viable.

So §12's STOP was a verdict on the account, not on the activity. The edge is
there; retail fees and queue position are what consume it.

### The real difference is how fast you learn, not how much you earn

ATOMUSDT, back-of-queue bucket, one day: 8,470 fills, mean +1.842bp, std
5.868bp. Fills are **not** independent — a maker carries inventory, so
consecutive fills share a common shock. Measured autocorrelation runs +0.181,
+0.154, +0.058, +0.079, +0.045 over the first five lags, giving a variance
inflation of **3.26x** and an effective sample of 31% of the fill count.

Even after that correction:

```
 maker fee  net/fill  fills to t=1.96   at 1,000 fills/day
      2.0bp  -0.158bp           never               never
      0.5bp  +1.342bp             239            0.2 days
      0.0bp  +1.842bp             127            0.1 days
     -0.5bp  +2.342bp              79            0.1 days
```

**Hours, against 26.7 years for 60/40 and ~17 years for the crypto agent.**

That is the whole point, and it reframes §13. The problem with every prediction
strategy tested here was never that its edge was small — it was that confirming
a small edge needs decades of history, and history cannot be bought at any
price. Liquidity provision has the same small edge and **thousands of
independent-ish trials a day**, so the same statistical confidence arrives
before lunch. Capital cannot buy history. It does not need to, because this
kind of edge comes with breadth attached.

### Levered risk parity does not flip, and §11 overstated why

§11 concluded "All Weather is a cheap-financing strategy, not an
asset-allocation strategy." That is incomplete. Sharpe is invariant to leverage
*before* financing cost, so the **ceiling** of a levered sleeve is its unlevered
Sharpe:

```
 borrow rate   2.6x net ann   Sharpe   available to
        5.3%          4.21%    0.221   retail margin
        4.8%          5.01%    0.263   prime broker
        4.5%          5.49%    0.289   futures-implied
        0.0%         12.69%    0.667   nobody (free money)
```

Our unlevered inverse-vol sleeve is **0.667** against 60/40's **0.771**. Even
free money leaves it below the benchmark. Cheap financing is **necessary and
not sufficient**: the claim also requires an unlevered Sharpe above the
benchmark, which this five-sleeve version does not have. Whether Bridgewater's
much wider sleeve set clears that bar is a separate question and is **not
tested here**.

### Summary: what scales

| | changes with capital? |
|---|---|
| Fee tier | **Yes** — flips market making from 0/9 to 4/9 |
| Latency / queue position | **Yes** — 4/9 to 7/9 |
| Financing cost | Yes, but not enough to rescue a sub-benchmark sleeve |
| Capacity headroom | **Worse** — the crypto agent breaks even near $34m |
| Statistical power for predictions | **No.** History is not purchasable |

The categories that open up with capital are the ones whose edge is
**contractual rather than statistical** — a rebate is a term in an agreement,
not a hypothesis needing twenty years to test. That is the honest reason they
are interesting, and it is not the reason usually given.

## 15. Two adversarial reviews, and what they broke

Added 2026-12-18. Scripts: `scripts/power_check.py`, `signal_or_noise/micro.py`.
Two independent reviewers were pointed at §11–§14 with the code and the
question, not the conclusions. Both found conclusion-breaking errors. The
corrections below are verified independently, not taken on the reviewers' word.

**Sections 11, 13 and 14 are wrong as published. The errors run in opposite
directions, which is why neither was caught by reading.**

### Error 1 — the risk-free rate (conclusion-breaking)

`RF = 0.043` is the 3-month T-bill **as of December 2026**. It was subtracted
as a flat constant across the whole 2006–2026 sample.

```
realized mean cash rate, ETF panel window 2006-02 -> 2026-10 :  1.675%/yr
                                       code assumed          :  4.300%/yr
                 of which 2009-01 -> 2015-12 averaged         :  0.043%/yr
                          2020-01 -> 2022-03 averaged         :  0.204%/yr
```

A 2.6pp error on every excess return, for twenty years. Recomputed against the
realized Fama-French RF series — which this repo already had cached:

```
                     ann    vol   Sh@4.3%  yr@4.3%  Sh@real  yr@real      t   sig?
D1 SPY buy & hold  11.95%  19.3%    0.397    24.4y    0.658     8.9y   3.00    YES
D2 60/40 SPY/IEF    8.50%  11.1%    0.379    26.7y    0.747     6.9y   3.40    YES
D3 equal-weight 5   6.74%  11.2%    0.218    80.9y    0.519    14.3y   2.36    YES
D4 inverse-vol 5    4.88%   7.3%    0.079   617.6y    0.458    18.4y   2.08    YES
D5 equal-risk 5     4.54%   6.7%    0.035  3091.9y    0.454    18.6y   2.07    YES
D6 dual momentum    7.42%   9.3%    0.336    34.0y    0.745     6.9y   3.40    YES
```

**All six are significant. All six have enough history.** §11's closing claim —
*"Not one strategy tested, including the 60/40 benchmark, has enough history to
be confirmed"* — is **false**. 60/40 needs 6.9 years, not 26.7, at t = 3.40.
Equal-risk needs 18.6, not 3,092.

The underlying mistake is not arithmetic. A constant forward hurdle is a fine
way to ask *"would I rather hold cash at today's rate?"* It is not a way to ask
*"was this significant historically?"* Those need different rates, and the code
used one for both, then the prose narrated the output as a fact about risk
premia and about statistical power in general. `signal_or_noise/french.py` now has
`risk_free()` for the retrospective question; `RF_HURDLE` is kept and labelled
for the forward one.

### Error 2 — the market-making economics (conclusion-breaking)

Three separate defects, each sufficient on its own:

**(a) The effective half-spread is a tautology.** The touch is reconstructed
*from* the prints, so on a print at the ask the ask *is* that price, and
`side*(price - mid)` collapses to `(ask-bid)/2` identically — verified to
7e-15. `eff` carries no information about makers, can never be negative, and
a reviewer's placebo test (shuffling `is_buyer_maker`, destroying all side
information) still yields **+0.44bp**, about 43% of the real reading.

**(b) The headline was equal-weighted per print.** ATOM's median print is
**$9.47**. Weighting by dollars instead, which is what a P&L is:

```
         equal-weighted    dollar-weighted    at ZERO maker fee
mean over 8 ATOM days   -1.224 bp         -2.402 bp         -0.402 bp
days positive              0 / 8             0 / 8              3 / 8
```

§12's `net avg +1.206 bp` for ATOM is **−2.917 bp per dollar**. The profitable
buckets held 3% of the dollar volume. Independently reproduced here.

**(c) 2026-11-03 was the best day in the sample.** The reviewer ran 22 ATOM
days: back-of-queue net was positive on **0 of 22**, and the day §12 and §14
quote is the maximum. Our own 8-day re-check agrees: 0 of 8 positive.

Two further defects, reported and not independently re-verified here: the
size-bucket **queue proxy is invalid** (45.6% of prints consume the entire
touch queue, and the size gradient survives among prints that consume *less*
than the whole queue, where no back-of-queue maker can be filled — so it
measures price impact, Kyle's lambda, not queue position); and honest
round-trip accounting including inventory gives **−$1,907 for the day**, or
+0.48bp per fill at a zero fee rather than +1.845.

> **§14's market-making section is withdrawn.** "0/9 → 2/9 at zero fee → 4/9
> with a rebate → 7/9 with colocation" is built entirely on the equal-weighted
> per-print statistic, which reverses sign under dollar weighting. There is no
> fee tier in evidence at which this is profitable.

> **§12's STOP verdict stands and is stronger than it claimed** — ATOM is
> negative dollar-weighted on every day tested, negative in round-trip P&L, and
> negative even at a zero maker fee. But §12 reached the right answer through a
> tautological spread measure, an equal-weighted mean dominated by sub-dollar
> prints, an invalid queue proxy, and the most favourable day in its sample.
> **Right answer, wrong reasons, and the reasons were what we published.**

### Error 3 — `bookTicker` does exist

§12 states the archive publishes no quoted bid/ask for USD-M futures. It does,
daily, from **2023-05-16 to roughly 2024-02**. Every date probed when writing
§12 was 2024-06 or later — i.e. entirely after the series ended — and absence
on five dates was reported as absence everywhere. Confirmed: 2023-05-16,
2023-12-05, 2024-01-15, 2024-02-20 and 2024-03-01 all return HTTP 200.

This matters beyond the fact: queue depth, the one quantity §12 says the data
cannot provide and whose absence forced the invalid proxy, is in
`best_bid_qty`/`best_ask_qty`. **The load-bearing claim was testable and was
not tested.**

### Smaller corrections, all against our own framing

- **§13 used Bonferroni where BH was run.** The "if all 32 were real" rows
  assume nothing else is significant, which is the opposite of the hypothesis
  being entertained. Under BH, expected hits rise **2.5–3.3×**: at Sharpe 0.25,
  2.77 expected rather than 1.11. §13 therefore *understated* the battery's
  power — it over-corrected in its own favour.
- **"Reliably" was the 50% figure.** 0.65 is the coin-flip threshold; the
  80%-power number is 0.83. The section should lead with 0.83.
- **One-sided and two-sided are mixed.** §6 and §11 use 1.96; `power_check.py`
  uses 1.645. A 30% swing on every years figure.
- **§6 and §11 give 6.5 and 26.7 years for the same strategy** — raw Sharpe
  versus excess Sharpe, unflagged. With the realized rate it is 6.9.
- **Dependence was ignored in P(0).** At ρ ≈ 0.5, the "all 32 real at Sharpe
  0.38" row moves from P(0) = 2.3% to ~38%, so it no longer excludes anything.
- **`VARIANCE_INFLATION = 3.26` is not reproducible from the five lags quoted
  beside it**, which give 2.03. It is a hard-coded constant with no script that
  derives it.
- **`tick_size()` is correct** — exact on 10 of 10 symbol-days. A ZIL mismatch
  against live `exchangeInfo` was *my* error: `exchangeInfo` is a live snapshot
  and ZIL's tick was cut from 1e-6 to 1e-7 after the measurement dates. The
  FINDINGS wording should still say "observed increment on that date".

### What survives

1. **§12's STOP.** Market making is not reachable here — now on stronger
   evidence than the version published.
2. **The timing strategies failed on samples that had real power.** That is the
   genuine finding, and §13 obscured it by claiming the battery could see
   nothing.
3. **The audit caught its own errors again** — now nine, of which seven would
   have produced a false positive.

### What this says about the method

§13 was written to correct an over-confident negative and over-corrected into a
different error. The supportable conclusion is narrower than either:

> The **timing** strategies failed on samples that had real, if modest, power.
> The **diversified holdings** they were measured against were statistically
> significant all along, and were hidden by a mis-specified cash rate.

That is nearly the opposite of what §11 and §13 say, and it was found by two
reviewers in under twenty minutes each, because they were given the code and
the question rather than the conclusion.

## 16. The POC: selling the question instead of the answer

Added 2026-12-18. Module: `signal_or_noise/verify.py`. CLI: `scripts/verify_claim.py`.
Page: `docs/poc.html`, built by `scripts/build_poc.py`.

Sections 4 through 15 are a twelve-part account of failing to answer *"does
this strategy work?"* -- 32 tests, 0 survivors, two conclusion-breaking errors
caught only by adversarial review. That is an expensive negative. It is also,
read the other way round, the only genuinely transferable thing here: **we now
know what it costs to find out, and almost nobody prices that before they
start.**

So the product does not answer the question we failed to answer. It answers
the one that always has an answer:

> Could this track record have distinguished the claimed edge from luck
> **at all**?

That is arithmetic on sample size. It does not require agreeing about markets,
it cannot be rebutted by describing a process, and it is computable in
microseconds from three numbers a manager can put in an email: how long the
record is, how big the claim is, and how many variants were tried.

### What it computes

| | |
|---|---|
| **Selection benchmark** | Expected Sharpe of the *best* of N null variants. The bar is this, not zero. Bailey & Lopez de Prado's Gumbel approximation, reused from `evaluate.expected_max_sharpe`. |
| **Detection floor** | Smallest annual Sharpe the record could resolve at 80% power, two-sided, after pricing in N. |
| **Deflated Sharpe** | Probability the true Sharpe beats the selection benchmark, given length, search and return shape. |
| **Haircut** | Harvey & Liu (2015): what survives knowing how many attempts produced the claim. |
| **De-smoothing** | Lo (2002): naive sqrt(12) annualisation assumes independent months. A lag-1 of 0.30 inflates a reported Sharpe by **32%**; 0.45 inflates it by **55%**. |

The verdict is one of ESTABLISHED, NOT ESTABLISHED, IMPLAUSIBLE, INSUFFICIENT
DATA. **NOT ESTABLISHED is not a refutation** and the wording says so: a claim
below its own detection floor is *unaddressed*, which is a worse position for
an allocator than being wrong, because the record cannot speak to it in either
direction.

### Why this is defensible where the rest of the project was not

Every number in sections 4-15 was a claim about markets, and three of them
turned out to be claims about our own arithmetic. The POC makes no claim about
markets at all. Its inputs are supplied by the counterparty, every one of them
makes the answer *better* for the counterparty when given honestly, and the
single input that does damage -- the variant count -- is one a manager who
refuses to supply has answered a different way.

### The demonstration is our own failure

`scripts/verify_claim.py --demo` runs seven records. Four are illustrative
archetypes. Three are real and measured in this repository, and the last of
them is the error of section 14:

```
track record                            claim  floor    need   have      verdict
The three-year wonder  [illustrative]    1.20   2.95   18.0y   3.0y  INSUFFICIENT
The quiet credit fund  [illustrative]    1.80   1.66   14.2y   7.0y  INSUFFICIENT
The quant shop's best  [illustrative]    2.10   2.91    9.6y   5.0y  INSUFFICIENT
The long boring one    [illustrative]    0.90   0.71   13.7y  22.0y          PASS
60/40 SPY/IEF          [measured here]   0.75   0.62   14.0y  20.8y          PASS
Crypto perps agent     [measured here]   0.48   2.90  104.3y   2.9y  INSUFFICIENT
ATOM market making     [OUR OWN ERROR]  184.00  14.62   <0.1y   0.1y   IMPLAUSIBLE
```

The last row is the point. A tool that cannot flag its author's worst mistake
is not a product, so that case is a **test**, not a slide:
`test_our_own_market_making_claim_is_flagged_implausible`. The credit fund is
the commercially interesting one -- a claimed 1.80 is really **1.16** once
de-smoothed, on half the history it would need.

Note what the second-to-last row does to our own agent: at Sharpe 0.48 with 32
variants tried it needs **104 years** and has 2.9. We built that agent before
we could have learned anything from it, which is the mistake the product
exists to stop someone else making.

### The page checks itself in front of the customer

`docs/poc.html` reimplements the model in JavaScript so it runs from a file
with no install. Reimplementing math in a second language is how two versions
drift apart silently, so `scripts/build_poc.py` bakes **278 reference values
computed in Python** into the page, and the page recomputes all of them on load
and prints the agreement in the corner. Green with the maximum relative
difference, or red with the count that disagreed.

This caught a real bug on the first build: the Chebyshev argument in the
JavaScript `erfc` was `t - 0.5` where Numerical Recipes uses `4t - 2`, which
moved the detection floor from 2.95 to 2.83 and the years-needed from 18.0 to
16.4 -- wrong, plausible, and invisible to inspection. It is now pinned by
`tests/test_poc_page.py`, which runs the page's own JavaScript under node and
fails on any drift, plus a staleness check that the committed page matches a
fresh build.

Current agreement: **278 checks, max relative difference 2.7e-12.**

### What it deliberately does not do

It prices sample length, search intensity, return shape and smoothing. It does
**not** see leverage, liquidity, counterparty risk, fraud, or a regime that has
ended. A PASS means the claim is *answerable and answered on its own numbers*,
not that the money is safe. That limitation is in the page, in the module
docstring, and pinned by a test, because the failure mode of a tool like this
is someone quoting the PASS without the sentence after it.

## 17. The desk: a supervisor that fires agents, and says when it cannot

Added 2026-12-18. Module: `signal_or_noise/desk.py`. CLI: `scripts/run_desk.py`.
Page: `docs/desk.html`, built by `scripts/build_desk_page.py`.

Six strategy agents, $1,000 each, 45 Binance perpetuals, 2021-01 to 2026-11,
costs charged, one lag. A supervisor reviews them every 21 days on the four
numbers a desk actually uses -- net P&L, win rate, max drawdown, risk-adjusted
return -- ranks them, and fires the failures. Each agent is a signal already in
`signal_or_noise/signals.py` and already tested; only the rule each follows differs.

The rules are fixed in `desk.Rules` **before** the run, and the dataclass is
frozen so they cannot be edited after seeing the leaderboard.

### The one design decision that matters

Firing is split into two rules that are not the same kind of decision:

- **FIRED_RISK** -- the agent breached its drawdown limit. No statistics. It is
  immediate, and it is correct *even if the agent was secretly brilliant*.
- **FIRED_PERFORMANCE** -- the agent is genuinely worse than luck explains.
  This is an **inference**, and `verify.minimum_detectable_sharpe` says whether
  there is enough history to support it, pricing in that we review six at once
  and fire the worst -- which is a search, and therefore the same selection
  problem as the rest of this document.

Everything between -- negative, ugly, unresolvable -- is **REVIEW**, and the
desk says so rather than inventing a verdict.

### Result

```
fired for risk          5    TREND, BREAKOUT, REVERSAL, SCALPING, MACRO
fired for performance   0    --
still running           1    PASSIVE
```

**Not one agent was ever fired for being bad at its job.** Every termination was
a risk decision. Of 196 scorecards, 32 (16%) showed an agent losing money that
the desk had no statistical basis to fire.

The sole survivor is PASSIVE -- volatility-targeted buy and hold, the benchmark,
not a strategy. The same ending as sections 4 through 13, reached by a
completely different route.

### It is not an artefact of the risk limit

```
dd limit  reviews  cards   risk   perf   negative but unresolvable
    -25%       34     83      6      0          15 (18%)
    -35%      101    196      5      0          32 (16%)
    -50%      101    306      5      0          84 (27%)
    -75%      101    469      2      0         190 (41%)
    none      101    606      0      0         298 (49%)
```

The performance column is zero in every row **including the row with no risk
limit at all**, where nothing forces anyone out and nearly half of every
scorecard shows a losing agent that cannot legitimately be fired.

### Why it is always zero

The smallest annual Sharpe a desk of six can distinguish from luck:

```
  days live     years    floor
         60       0.2    10.17
        250       0.7     4.96
      1,000       2.7     2.48
      2,000       5.5     1.75
     10,000      27.4     0.78
```

A genuinely bad strategy runs about -0.5 to -1.0. The floor does not reach 1.0
until roughly **10,000 trading days -- twenty-seven years**. Below that,
"underperforming" and "unlucky" are the same picture.

### The sharpest case

**TREND was terminated up +190.7% with a Sharpe of +1.13** -- the best agent on
the desk -- because its drawdown from peak breached the limit. MACRO was
terminated at a *positive* Sharpe of +0.44. Both are the risk rule working
exactly as designed.

That is the whole point, in one row: a leaderboard sorted by P&L makes "cut the
risk" and "this one has no skill" look like the same decision. They are not.
The first is cheap, immediate and defensible. The second is an inference that,
on daily data, a small desk essentially cannot make.

### Scope

A paper desk on historical data. It places no orders and holds no keys. Six
signals are not a survey of what is possible -- a different six would reorder
the leaderboard and would not move the arithmetic underneath it. The claim is
about what a supervisor can **know**, not about which strategies are good.

## 18. Making the six agents real, and what that cost

Section 17's desk is a supervisor over six **return streams**. The streams come
from `portfolio.backtest`, which computes a whole history at once. That is the
right tool for the question §17 asks and the wrong thing to call an agent:
nothing holds a position, nothing is ticked, and there is no state to be wrong
about. Calling it "six agents" would have been a presentation claim resting on
no mechanism.

`signal_or_noise/livedesk.py` gives each strategy an actual `paper.Account` -- signed
lots with average entry prices, fills that cross the spread, settled realised
P&L, persisted JSON state -- and advances all six one day at a time. Over
2021-01-01 to 2026-11-30 the six made **126,586 fills and paid $534.46 in
fees**, and the desk returned **+32.2%** against the backtest's **+33.3%**.
Every number on `docs/desk.html` and in the carousel now comes from that run.

### Two implementations is two chances to be wrong

The point of building it twice is that the two must agree, and the first time
they did not the reason was a genuine bug rather than a convention.

**Positions were being closed at their entry price.** Fourteen symbols vanish
from the cached panel on 2022-02-26 and never return. Closing a position whose
symbol has lost its price at `lot.entry` silently erases whatever unrealised
P&L had accrued since entry. That single day moved TREND by **3.1%** and was
the only disagreement in 425 days. The fix is to exit at the last known mark;
`tests/test_livedesk.py` exists because of it.

Two of my own hypotheses for the gap were wrong before that one was right. I
blamed the turnover convention, then the dust threshold, and measured both:
dust made no difference and the zero-cost curves still diverged. What located
it was a daily-return diagnostic -- correlation 1.0, mean difference 0, one
outlier day -- not more reasoning about conventions.

**After the fix, with both cost models zeroed, the worst agent drifts 0.99bp
over eighteen months.** That is the load-bearing number: it says the position
accounting, the lagging and the gross cap are the same in both paths.

### Where they legitimately differ

With real costs the live desk runs **84-133bp below** the backtest per agent
(PASSIVE only -8.9bp). This is not an error in either one. `portfolio.backtest`
charges `|target - target.shift(1)|`, the change in *target weight*. A real
account also has to pay to rebalance **price drift**: a position that doubled
is now too large a share of equity, and bringing it back to target is turnover
the vectorised version never sees. Measured, the live agents trade **1.06x to
1.54x** the backtest's turnover, and PASSIVE -- which barely rebalances -- is
the one with almost no gap. The backtest is therefore slightly optimistic about
cost, by an amount that scales with how often a strategy needs to re-size.

Three differences are deliberate and flagged rather than discovered: interest
is off (`rf_annual=0`, so the live desk reports the same numbers as the
published backtest; turning it on lifts every agent and breaks parity
honestly), funding is off (matching `desk.agent_returns`, because the cached
panel has no funding series), and there is no no-trade band (one would make the
live curve diverge for a reason unrelated to supervision).

### Two bugs that only a live path can have

**A warmup that desynchronised the clocks.** `backfill` and `run_live`
defaulted to `warmup=120`, which started the live agents 120 trading days after
the backtest's clock and so skipped the early-2021 rally. The desk returned
**-22.1%** instead of +33.3% -- a number that looked like a finding and was an
off-by-120-days. The default is now 0.

**A supervisor with no memory.** `tick_all` ticks whatever it is handed, which
is correct inside `run_live` because that function holds `live` in a local
variable. On a **timer** there is no enclosing loop. The first version of
`signal-or-noise-desk.service` would therefore have read a fresh state every morning,
found all six employed, and resurrected the five terminated agents -- the
leaderboard would have said FIRED while the accounts kept filling. The fix is
`data/desk/desk_state.json` (who is live, each agent's peak, the day count, the
review log) and `livedesk.tick_desk`, which reads it, ticks only the employed,
and reviews on the same cadence the backfill did. Four tests pin this,
including one that ticks day by day and asserts the review days match
`run_live` exactly.

### What it does and does not establish

It establishes that the §17 result is not an artifact of vectorisation: six
agents that actually held positions, crossed the spread and paid fees reached
the same verdicts on the same dates. **Five terminations, all for risk, none
for performance** -- TREND still cut at +185.7% and Sharpe +1.11 -- and 33 of
195 scorecards (17%) negative but unresolvable. The sensitivity sweep still
shows a performance column of zero at every drawdown limit from -25% to none.

### Closing the gap between the archive and today

The first version of the timer could not actually move the record forward.
data.binance.vision publishes **monthly**, so on 2026-12-18 the cached panel
ended 2026-11-30 and every tick reported "already ticked through 2026-11-30".
The mechanism was live and the record was frozen eighteen days in the past.

`live.py` already solved this for the console -- the archive with a REST tail
from fapi.binance.com joined onto the end, partial bars dropped, because a
forming daily bar's close moves all day. `livedesk.extend_with_live` puts the
desk on that footing and checks the join rather than trusting it: the two
sources must **overlap**, and a gap raises instead of interpolating. Measured
on the real panel, the overlap is 2,058 days and the maximum relative
disagreement is **exactly 0.0**. A disagreeing overlap stops the tick, because
stitching two sources that describe different prices invents a history.

A supervised desk needs one thing a dashboard does not: the missing days have
to be replayed **one at a time**. Reviews are due on a day count, so jumping
straight to the newest bar would skip every review in the gap -- an agent that
should have been terminated three weeks ago would simply never be. `catch_up`
walks the pending days in order, and refuses a gap larger than 400 days on the
grounds that that is a backfill, not a tick. On the first real run it replayed
17 days, landed a review on day 2163 (2026-12-03) where one was due, and
brought PASSIVE to 2026-12-17.

The archive itself is refreshed weekly by `signal-or-noise-panel.timer`, which keeps
it from drifting out of the REST tail's 1,500-bar reach and keeps the console
and the single agent current. A rebuild was verified to be deterministic:
same 45 symbols, same 2,526 bars, **maximum absolute difference 0.0** on every
shared bar, 50 seconds. `build_panel.py` refuses to write an empty panel and
renames a temp file into place, so a reader never sees half a pickle.

So the desk now advances daily and exits 3 only when there is genuinely no new
complete bar -- which is the intended way for a data outage to be visible in
`systemctl --user status signal-or-noise-desk` rather than silently producing flat
days.

What this still is not: it places no orders and holds no keys, and the five
agents terminated during the replayed history were terminated on history. What
is real is the bookkeeping and, from 2026-12-17 forward, the clock -- not the
market access.

## 19. A deposit is not a gain: how reallocation broke the risk rule

By 2026-12-18 the live desk held $7,931, and **$6,629 of it -- 84% -- sat frozen
in five terminated accounts earning nothing**. The supervisor can only ever lose
agents; it never redeploys what they leave behind. That looked like the obvious
next improvement, so it was measured before it was proposed.

| | desk return |
|---|---|
| no reallocation (published) | **+32.2%** |
| reallocate to the survivors | **-12.4%** |

Reallocation made it 44 points worse. The first explanation offered for that --
written down before it was checked -- was survivorship concentration: freed
capital goes to whoever has not blown up *yet*, so it piles into the next agent
about to draw down. **That explanation was wrong**, and the thing that showed it
was wrong was the list of termination dates.

### The termination dates give it away

```
no reallocation   MACRO@2021-05-27  SCALPING@2021-06-17  REVERSAL@2022-06-09
                  BREAKOUT@2022-06-30  TREND@2022-11-24

reallocating      MACRO@2021-05-27  SCALPING@2021-10-21  TREND@2022-11-24
                  BREAKOUT@2025-01-30  REVERSAL@2026-09-10
```

Reallocation did not concentrate capital into agents that then failed. It **kept
failing agents alive for years**. REVERSAL, a -0.59 Sharpe strategy that the
unmodified desk cut in June 2022, survived to September 2026 -- four extra years
of losing money on a growing pile of capital. Desk fees went from $534.46 to
**$1,949.64**, 3.6x, which is what being wrong for longer with more money costs.

### The mechanism

A drawdown limit here is `equity / peak - 1`, and `peak` is a high-water mark
updated once per bar as `peak = max(peak, equity)`. Move cash into an account
and its equity jumps. The peak does not move at the moment of the deposit -- but
on the very next bar it re-pegs to the new, larger balance.

**So the deposit resets the drawdown to zero.** An agent that had spent 20% of
its 35% risk budget is handed the whole budget back, funded by the agent that
just got fired for using up its own. The worst agents receive the most
reallocations, because reallocations happen when agents fail, and each one buys
the survivors another full drawdown's worth of runway.

The fix is one line: scale the peak by the same factor as the deposit, so
`equity / peak` is untouched. A deposit then changes how much the agent is
trading and nothing about how much trouble it is in.

| | desk return | fees | terminations |
|---|---|---|---|
| no reallocation | +32.2% | $534.46 | 5, all for risk |
| reallocate, peak re-pegs (the bug) | -12.4% | $1,949.64 | 5, but up to 4 years late |
| reallocate, peak scaled | **+39.3%** | $753.76 | 5, **identical dates** |

The identical dates are the proof. With the peak scaled, reallocation is
**risk-neutral by construction**: every agent is fired on exactly the day it
would have been fired anyway, and the only thing that changes is where the money
sits. `tests/test_livedesk.py` pins this, and pins the bug alongside it so it
cannot return quietly. In the vectorised path the same three runs give +33.3%,
-9.4% and +41.8%; the live figures sit below the backtest by the rebalancing
friction of FINDINGS 18.

### What this reverses

An earlier draft of this work claimed that idle capital was *why* the desk
showed a positive return -- that "remaining balance preserved" was accidentally
the better policy. **That was wrong.** Dead money is a genuine drag worth
**7.1 percentage points** over six years. Preserving the balance is a
presentation choice with a price, not a superior risk policy. What is true is
narrower and more interesting: reallocation is only safe once the risk rule is
measured on returns rather than on a balance that someone can top up.

The general form of this is not specific to this desk. **Any supervisor that
moves capital between agents and measures risk on account balance can have its
risk limit defeated by its own reallocation.** A fund that measures drawdown on
AUM rather than on returns has the same hole, and it opens widest exactly when
the fund is replacing a strategy that just failed.

### A second thing the live accounts exposed

"Trading access revoked" was not doing anything to the book. A terminated agent
simply stopped being ticked, so its 45 open perpetual positions stayed open
forever and its reported balance included unrealised P&L that was never settled.
A preserved balance that was never realised is a fiction, and reallocation
cannot move it, because only cash can be moved.

Terminating now flattens the book at that day's marks, through the same
audited `trade` path as everything else, so the exit crosses the spread and pays
a fee like any other. Across the whole desk that costs **$3.31** -- fees go from
$534.46 to $537.77 and the desk from $7,931 to $7,927. TREND's preserved balance
falls from $2,857 to $2,855. The published figures are therefore materially
unchanged, which is worth stating plainly: the fiction was small. It was still a
fiction, and the balances are now numbers the account actually holds.

`paper.Account.transfer` records every cash movement, so equity always
decomposes into what an account earned and what it was given. An equity curve
that shows a deposit as a return is the first thing a track record must not do.

## 20. Breeding agents, and three corrections that did not work

The desk of FINDINGS 17 has six fixed strategies. The obvious extension is to
let it generate its own: mutate, cross, select, repeat. `signal_or_noise/genome.py`
and `signal_or_noise/evolve.py` do that. The evolution took an afternoon and worked
immediately. Everything interesting here is about why that is the easy half.

### The number that decides how to build it

An evolutionary search is a **multiple-testing machine**. Every generation
multiplies the trials, and `verify.selection_benchmark` prices exactly that.
On the 2,178 days of daily history this project has:

| population searched | trials | best Sharpe from **pure noise** | detectable Sharpe |
|---|---:|---:|---:|
| the published desk | 6 | 0.53 | 1.68 |
| 10 agents x 5 generations | 50 | 0.93 | 2.08 |
| 20 x 10 | 200 | 1.13 | 2.28 |
| 50 x 20 | 1,000 | **1.33** | 2.48 |
| 100 x 50 | 5,000 | 1.51 | 2.66 |

TREND, the best agent the published desk ever produced, scored **1.11**.

So a modest run -- 1,000 trials, two afternoons on a Raspberry Pi -- reliably
manufactures something that *looks better than anything real in this project
and is nothing at all*. That is not a risk to be managed with care; it is the
expected output. Selecting on raw performance is selecting on noise, and the
longer it runs the more convincing the noise gets.

### The space is small enough to tell the truth about

The genome is not generated code. It is a handful of parameters over signals
that already exist and were already tested: family (`tsmom`, `xsmom`, `bh`),
lookback, scale, vol window, quantile, skip, sign, gross cap. That makes the
space **2,784 agents** -- enumerable in about six minutes, which removes the
usual excuse. Evolution's claim to usefulness is that it finds good candidates
without evaluating everything; at this scale that claim can simply be checked.

Scoring every one of the 2,784, training to 2025-06-30 and holding out
everything after:

| | agent | Sharpe in | Sharpe out |
|---|---|---:|---:|
| best **in sample** | `-xsmom(180,q0.4,s5)` | **+0.86** | +0.34 |
| best **out of sample** | `tsmom(60,vol,v90)` | +0.22 | **+1.37** |

Rank correlation between the two columns: **+0.296**. The in-sample winner
keeps 40% of its score; the agent that actually worked was unremarkable
beforehand.

The honest counterweight, which points the other way: the top ten in-sample
have a **median out-of-sample Sharpe of +0.20**, against **-0.33** for the
space as a whole. Searching is worth about half a Sharpe point. It is the
*winner's own number* that is inflated, not the exercise.

### The redundancy nobody declared

`gross_cap` scales every position uniformly, so it cannot change a Sharpe
ratio. It is in the gene space anyway, because it changes what an agent does
on a real account. The consequence is that **2,784 genomes produce only 780
distinct Sharpe values** -- a threefold redundancy built into the search by
construction.

`verify.effective_trials` finds it without being told. It is the Li & Ji (2005)
eigenvalue estimator of the effective number of independent tests, borrowed
from statistical genetics, where linked markers pose the identical problem: it
is M for independent tests and 1 for identical ones. On a sample of 400
genomes from the space it returns **82** -- a crowding factor of **4.88x**.

I first extrapolated from that sample and wrote that the full space must be
worth "roughly 570 independent bets". Then I measured it: all 2,784 genomes
over the 1,642 training days come to **216 effective trials**, a crowding
factor of **12.9x**. The extrapolation was wrong by a factor of 2.6, and in
the dangerous direction -- it would have deflated too hard. M_eff is strongly
*sublinear* in the number of candidates, which is obvious in hindsight: a
correlation matrix of 2,784 strategies built from 1,642 days has rank at most
1,642 to begin with, and this space is far more structured than that.

So: a search that advertises 2,784 trials has made 216 independent bets. The
raw count is the wrong correction in both directions -- deflating by 2,784
throws away real findings, deflating by 1 endorses noise -- and guessing the
middle is also wrong. It has to be computed. In a *breeding* process the gap
is wider still, because a child differing from its parent by one lookback is
very nearly the same trial: over a typical run here, 166 distinct genomes are
worth **31 independent trials**.

The exhaustive run is the clean illustration. Its winner scored **+0.86** in
sample. The bar set by 2,784 raw trials is 1.67; the bar set by the 216
effective trials it actually spent is **1.32**. Even after the correction that
works in its favour -- cutting the trial count by a factor of thirteen -- the
best agent in the entire genome space does not clear its own search.

### A uniform haircut cannot change who wins

The first corrected fitness subtracted the whole search's selection benchmark
from every candidate's Sharpe. It is the obvious correction and it is a
mathematical no-op for selection: the benchmark depends on the trial count and
the sample length, both shared, so it is *the same constant for everyone*, and
subtracting a constant reorders nothing.

Measured rather than argued: over 24 seeds, the `sharpe` and `deflated` runs
produce **identical** winners, identical final populations and identical trial
counts, every time. `tests/test_evolve.py` pins it.

**Pricing a finished result and steering a search are different jobs.** The
deflated Sharpe is a verdict. It says whether the winner is believable. It
cannot make the search find a better one.

### The correction that made things worse

The second corrected fitness is a real selection pressure. Instead of one
shared constant it charges each candidate for the crowding of *its own*
neighbourhood -- `verify.local_crowding`, the row sums of squared correlation
against everything the search has already evaluated. A genome surrounded by
near-clones pays; an unusual one does not. The reasoning is that a result
found in a crowded region got more lottery tickets, so it should clear a
higher bar.

Paired against `sharpe` over 24 seeds -- identical seeds, identical
populations, identical data, training to 2025-06-30, scored on the held-out
remainder:

| | `sharpe` | `priced` |
|---|---:|---:|
| distinct genomes evaluated | 166 | 193 |
| effective trials (M_eff) | 31.3 | 38.1 |
| **mean out-of-sample Sharpe of the winner** | **0.508** | **0.421** |

Paired difference: mean **-0.087**, sd 0.139, **t = -3.06**. Better in 1 seed
of 24, worse in 10, identical in 13.

The crowding penalty **significantly hurts**. It does exactly what it was
designed to do -- it explores more (193 genomes vs 166) and spreads out more
(M_eff 38 vs 31) -- and the agents it comes back with are worse.

The explanation is uncomfortable once seen. Penalising crowding pushes the
search toward *isolated* genomes, and a genome is isolated because it is
**idiosyncratic**. Idiosyncratic is what fitting noise looks like. A candidate
whose near-neighbours all score well is sitting on a plateau; a candidate
alone in its region is sitting on a spike, and spikes do not survive contact
with a held-out window.

So the same correlation matrix answers two questions with **opposite signs**:

- **When pricing** a finished result: correlated candidates are *redundant*.
  They shrink the effective trial count. More correlation -> weaker correction.
- **When selecting** during a search: correlated candidates are *corroborating*.
  They are independent-ish confirmations that the region is real. More
  correlation -> more confidence.

Nothing in the multiple-testing literature is wrong here. The error was mine:
I took a correction built for the first question and wired it into the second.

### Testing the opposite sign, and finding a bug instead

That reading makes a prediction, so it was worth one more run. `fitness =
"plateau"` uses the identical correlation matrix with the sign reversed: a
candidate's score becomes the **correlation-weighted mean Sharpe of its
neighbourhood** rather than its own number. It is not a haircut -- nothing is
subtracted. A spike surrounded by failures gets pulled down; a modest result
in a region that works gets pulled up. "Pick the plateau, not the peak."

Over 24 paired seeds it returned a flat answer: mean **-0.014**, sd 0.196,
**t = -0.34, p = 0.74**, 95% CI [-0.10, +0.07]. I wrote that up as a clean
negative and moved on to putting the winners on real accounts.

**The number was meaningless.** My first implementation weighted the
neighbourhood by `rho**2`, which scores +0.9 and -0.9 identically. So a
genome's neighbourhood included its own **sign-flipped twin**, whose Sharpe is
roughly the negative of its own -- and averaging the two pulls every score
toward zero and makes the `sign` gene nearly inert. The diagnostic that caught
it was not a code review. It was measuring the rosters the thing staffed:

| | mean pairwise \|rho\| | mean pairwise rho | M_eff of the six | families |
|---|---:|---:|---:|---:|
| `sharpe` | 0.93 | **+0.93** | 2.2 / 6 | 1.1 |
| `plateau`, as first written | 0.74 | **+0.01** | 2.8 / 6 | 1.5 |
| six random genomes | 0.28 | +0.04 | 4.6 / 6 | 2.8 |

High absolute correlation with a net correlation of zero is the signature of a
book full of long/short pairs of the same thing. It was staffing desks with
six buy-and-hold variants pointing in opposite directions -- a market-neutral
mush that cancels itself out. Whatever that measured, it was not
plateau-seeking.

The fix is one line: weight by the **signed** correlation, clipped at zero. An
anti-correlated twin is contradiction, not corroboration, so it gets no vote;
a candidate always carries its own at full weight. `fitness="plateau-sq"`
still reproduces the broken version, because a number this section reports
should stay reproducible, and `tests/test_evolve.py` pins the distinction on a
constructed case where the broken weighting drags a 1.0 Sharpe down to 0.26.

### A Sharpe ratio is not a desk

Everything above scores candidates on frictionless daily returns and reports
the **single in-sample winner**. That is the right unit for the
multiple-testing arithmetic and the wrong unit for a claim about a desk: it
charges nothing for the round trip, caps no exposure, and fires nobody.
FINDINGS 18 is the cautionary case. So `evolve.employ` puts the best six
genomes on six real `paper.Account`s through exactly the same
`livedesk.run_live` the published desk uses, on the held-out window only, and
`best_genomes` refuses to rank on `sharpe_oos` so the staffing cannot peek.

Sixteen seeds, training to 2025-06-30, each desk trading the 518 held-out days
with the published rules and the same 7bp round trip:

| | desk return | winner's OOS Sharpe | mean rho of the six | M_eff of the six | fired |
|---|---:|---:|---:|---:|---:|
| `sharpe` | **+9.0%** | 0.490 | +0.93 | 2.2 | 0.3 |
| `plateau` (fixed) | -7.8% | 0.503 | +0.99 | 2.0 | 0.0 |
| `plateau-sq` (broken) | -5.5% | 0.470 | +0.01 | 2.8 | 1.3 |
| six random genomes | -8.5% | -- | +0.04 | 4.6 | 1.5 |
| **the published desk** | **-17.0%** | -- | -- | -- | 4 of 6 |

Paired against the random-genome control: `sharpe` **+17.5 points of desk
return, t = +10.9, better in 16 seeds of 16.** Paired against `sharpe`:
`plateau` is **-16.8 points, t = -13.0, worse in 16 of 16.** (Read the first of
those with the walk-forward below, which holds the search fixed and varies the
window instead: over six windows the same edge is **+6.1 points at t = +1.61**,
and +17.5 is what this one window paid.)

**The two measurements disagree, and the disagreement is the finding.** On the
metric this section used for most of its length -- the out-of-sample Sharpe of
the single in-sample winner -- `sharpe` and `plateau` are indistinguishable:
+0.013, **t = +0.21**, plateau ahead in 10 seeds of 16. On a desk they are not
close, in the same seeds, from the same runs.

The mechanism is visible in the roster columns. Both arms usually find the
*same* single winner, which is why the Sharpe column cannot separate them. The
difference is the other five seats. `sharpe` fills them with agents correlated
+0.93 **with the winner**; `plateau` fills them with agents correlated +0.99
**with each other**, clustered around the densest part of the space rather
than the best part. A neighbourhood average ranks dense regions highest, and
dense is not good.

Two honest caveats. First, the published desk is the worst arm here, and
random genomes beat it in 16 seeds of 16 -- so "evolved beats published" is
mostly "this particular window punished the published six", not evidence for
evolution. The clean comparison is `sharpe` against random, and that one is
unambiguous. Second, 16 seeds vary the *search*, not the *market*: this is one
cut date and one 518-day window, so the +17.5 points is a measurement of this
window, not an expectation. **That second caveat is tested in the next
subsection, and it is the one that holds**: over six windows the edge falls to
+6.1 points.

### The second caveat was the finding: six cuts, not one

The sentence above -- "16 seeds vary the search, not the market" -- was written
as a hedge. Tested, it turns out to be the result. Six cut dates, six months
apart, six seeds each, every desk trading its own held-out window under the
published rules and the same 7bp round trip:

| cut | held-out days | published | random | evolved | edge | sd | evolved wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2023-06-30 | 1,249 | -11.4% | -11.8% | -15.2% | **-3.4%** | 25.4 | 4 of 6 |
| 2023-12-31 | 1,065 | -17.3% | -15.9% | -10.7% | +5.2% | 12.8 | 3 of 6 |
| 2024-06-30 | 883 | -11.7% | -14.3% | -18.1% | **-3.7%** | 9.1 | 2 of 6 |
| 2024-12-31 | 699 | -30.9% | -17.4% | -10.3% | +7.1% | 4.2 | 6 of 6 |
| 2025-06-30 | 518 | -17.0% | -11.2% | **+9.6%** | **+20.8%** | 4.8 | 6 of 6 |
| 2025-12-31 | 334 | -16.7% | -0.9% | +9.3% | +10.3% | 6.7 | 6 of 6 |

**The single-cut experiment was measuring its own window, and that window is
the best of the six.** At 2025-06-30 the walk-forward reproduces it almost
exactly -- +20.8 points against random, 6 seeds of 6, where the 16-seed run
got +17.5 -- so nothing was mis-measured. It was over-generalised. Pooled over
all 36 cut-seed pairs the edge is **+6.1 points, positive in 27 of 36**; at the
level that actually has independent information, the six cuts, it is **+6.1
points, sd 9.2, t = +1.61, p = 0.17, 95% CI [-3.6, +15.7]**. The interval
contains zero. On this evidence searching beats not searching **by an amount we
cannot distinguish from nothing**, and the correct restatement of the headline
is that one window gave +17.5 and six windows give an unresolved +6.

Three things in the table deserve naming rather than averaging away.

**The edge grows as the window shortens** (Spearman -0.77 between edge and
held-out days, p = 0.07). There are two readings and the data cannot separate
them. Either recent regimes suit these genomes, or -- more likely, and less
flattering -- a correlated six-agent desk needs time to find its drawdown, and
the 334-day window simply has not had it yet. The two negative cuts are the two
longest-but-one, and the 2023-06-30 cut carries an sd of 25.4 points across
seeds: over 1,249 days the arm's outcome is dominated by which genomes the
search happened to land on, not by the fact that it searched.

**The published desk loses in all six windows**, -11.4% to -30.9%. That is now
a fact about the published six rather than a fact about this cut, and it is the
one unambiguous thing this experiment added. §17-18's agents do not survive
contact with any of these windows.

**Evolved desks make money in only two of six windows.** The arm's absolute
returns are negative in four. "Beats random" and "makes money" are different
claims, and only the second is the product's problem.

This does not retract §20's *mechanism* -- the roster-correlation explanation
for why `plateau` fills the other five seats badly stands, and was never a
function of the cut date. It retracts the size of the effect, and it retracts
the confidence. The honest one-line version of this section is now: **the
search finds genomes that are not obviously worse than random, on six windows
of one 6.9-year crypto panel, and the published desk is worse than both.**

### The whole result lives inside 13 basis points

Everything above assumes the desk's own 7bp round trip -- 5bp taker fee plus
2bp slippage. No section of this file settles that number; it is
`signal_or_noise/paper.py`'s `SLIPPAGE`, and every backtest here inherits it.
That assumption was never stress-tested. It is now: the same six seeds, the
same 2025-06-30 cut, the same 518 held-out days, with only the cost per round
trip changed. Evolution is cost-blind, so each seed reuses its own roster
across all four levels and nothing but the fill price differs.

| round trip | evolved | random | edge | edge t | edge positive |
|---|---:|---:|---:|---:|---:|
| 0 bp (frictionless) | **+18.4%** | -5.8% | +24.3% | +8.34 | 6 of 6 |
| **7 bp (the desk's own)** | **+9.6%** | -11.2% | +20.8% | +10.70 | 6 of 6 |
| 20 bp | **-11.4%** | -17.9% | +6.5% | +3.94 | 6 of 6 |
| 50 bp | -30.3% | -26.9% | -3.4% | -1.47 | 2 of 6 |

**The evolved desk breaks even at 12.9bp and the advantage over random genomes
dies at 39.7bp** (linear interpolation between the bracketing levels). The
desk's assumed cost is 7bp. The entire profitable result therefore sits in a
**5.9bp band** between what the desk assumes it pays and what would wipe it out.

The slope says why. Going from 0bp to 7bp costs **1.26 points of return per
basis point**, which implies the desk turns over roughly **126x its notional
across 518 days** -- about a quarter of gross exposure replaced every single
day. That is what a 12-to-60-day momentum signal on 45 daily perp bars actually
does, and it means the strategy is a cost story before it is a signal story.
A desk this turnover-heavy is not being measured by its edge; it is being
measured by its broker.

Two readings, and this time they do not conflict.

The charitable one: 7bp on Binance perpetuals is not an invented number. 5bp is
the standard taker fee, 2bp of slippage on the liquid half of a 45-symbol
universe is if anything conservative, and a real desk would use maker orders
and pay less. On that reading 12.9bp is comfortable headroom.

The uncharitable one, which is the one this file is for: **nothing in any of
the 358 tests measures the real fill cost**, because the project has no
order-submission path by design (§7). Slippage at 7bp is an assumption
inherited from the literature and never confronted with a filled order. The
strategy's profitability is a *claim about execution quality* that the project
is structurally unable to verify, and the margin for being wrong about it is
six basis points.

This is the sharpest version of the honesty problem in this file. §21 found
that momentum's post-publication Sharpe does not clear its own detection floor.
This section finds that even taking the in-sample edge at face value, it
survives only if an untested cost assumption holds to within a few basis
points. The two failures are independent, and they point the same way.

### What it adds up to

Four fitness functions, one held-out window, and a result that changed twice:

| fitness | what it does | winner's OOS Sharpe | desk return |
|---|---|---|---|
| `deflated` | subtract the shared selection benchmark | **provably identical** | identical |
| `priced` | charge each candidate for its own crowding | **-0.09, t = -3.1** | not run |
| `plateau-sq` | the above with a sign bug | 0.470 | -5.5% |
| `plateau` | score the neighbourhood, not the candidate | 0.503 (t = +0.21) | **-7.8% (t = -13.0)** |
| `sharpe` | raw in-sample Sharpe | 0.490 | **+9.0%** |

**None of the three corrections beats the naive search**, and the one that
looked merely inert turns out to be clearly harmful once the agents have to
hold positions. Pricing a finished result and steering a search remain
different jobs.

What did come out better than expected is the **search itself**. Measured on
one winner's Sharpe, searching looked worth about half a point -- the top ten
of the exhaustive enumeration had a median out-of-sample Sharpe of +0.20
against -0.33 for the space. Measured as a desk on that same window, the search
is worth +17.5 points against random genomes in 16 seeds of 16 -- and measured
as a desk on **six** windows, **+6.1 points, t = +1.61, p = 0.17**, which is
not a result. The unit of measurement was wrong, and fixing it moved the number
up; the *number of windows* was also wrong, and fixing that moved it back down
past where it started.

The arithmetic still refuses to endorse the winner. A typical run evaluates
166 distinct genomes worth **31 effective trials** over 1,642 training days;
pure noise searched that hard returns a best Sharpe of 0.98, the raw count
would demand 1.28, and the mean winner scored 0.73 in sample and 0.49 out. It
does not clear its own bar. A desk of six such agents nonetheless made money
on the held-out window while a desk of six random ones lost it -- on two of the
six windows tested, and not on the other four. Holding all of that at once,
without resolving it in favour of whichever part is more flattering, is the
whole discipline this file is about.

## 21. Asking the data that discovered momentum whether it still exists

Twenty sections of this file say some version of the same thing: the effect
cannot be told from luck on the data available. The standing objection is
obvious and fair -- 2,178 days of one strange market is not much, and the
implementation might simply be wrong.

This section removes the objection by taking this project's code out of it.
Both agent families here are textbook effects with published factor returns
maintained by the people who found them, so the question "is momentum real,
and is it real *now*" can be asked of their data instead of mine.

| | source | what it is | span |
|---|---|---|---|
| cross-sectional (`xsmom`) | Fama-French **UMD** | winners minus losers, US equities | 1,198 months, **99.8 years** |
| time-series (`tsmom`) | AQR **TSMOM** | 12-month lookback, 1-month hold, 58 global futures | 497 months, **41.4 years** |

UMD is Jegadeesh & Titman (1993) as maintained by Ken French. TSMOM is the
updated and extended version of Moskowitz, Ooi & Pedersen (2012). Both are
**paper portfolios**: no transaction costs, no capacity limit, no borrow. They
are a ceiling on what the effects were worth, not an estimate of what anyone
earned -- which matters, because the recent numbers are already weak before a
single basis point is charged.

### Both were unambiguously real

| | months | years | Sharpe | t | p | detectable | clears |
|---|---:|---:|---:|---:|---:|---:|:--:|
| UMD, full sample | 1,198 | 99.8 | **+0.450** | +4.49 | <0.0001 | 0.28 | yes |
| TSMOM, full sample | 497 | 41.4 | **+0.981** | +6.31 | <0.0001 | 0.44 | yes |

Nothing here is an argument that momentum never existed. Over their full
histories both factors clear this project's own detection floor comfortably,
and TSMOM's 0.98 over forty-one years is a better result than anything in
FINDINGS 1-20.

### Neither post-publication sample clears its own floor

Splitting at each paper's **publication date** -- a date fixed before looking
at the series:

> **Off by one month.** The UMD row below drops December 1992: 791 months to
> 1992-11, Sharpe +0.533. Sections 23 and 24 take the pre-publication sample
> through 1992-12 inclusive and get 792 months, 66.0 years, **+0.537**. The
> inclusive reading is the right one -- Jegadeesh & Titman published in 1993,
> so all of 1992 is pre-publication -- and the difference, 0.0036 of Sharpe,
> changes no verdict in any of the three sections. Recorded because the same
> series is quoted three ways in this file.

| | period | months | years | Sharpe | t | p | detectable | clears |
|---|---|---:|---:|---:|---:|---:|---:|:--:|
| UMD | to 1992 | 791 | 65.9 | +0.533 | +4.33 | <0.0001 | 0.35 | yes |
| UMD | 1993- | 406 | 33.8 | **+0.284** | +1.65 | 0.098 | 0.48 | **NO** |
| TSMOM | to 2011 | 323 | 26.9 | +1.340 | +6.95 | <0.0001 | 0.54 | yes |
| TSMOM | 2012- | 173 | 14.4 | **+0.384** | +1.46 | 0.145 | 0.74 | **NO** |

A +0.38 Sharpe needs **53 years** to confirm at 80% power. The
post-publication sample has 14.4. A +0.28 Sharpe needs 97; it has 33.8.

### The two families do not say the same thing

This is where I had to slow down. The decay is **significant for TSMOM and not
for UMD**:

| | Sharpe before | after | drop | z | p |
|---|---:|---:|---:|---:|---:|
| TSMOM, all assets | +1.34 | +0.38 | +0.96 | **+2.89** | **0.004** |
| TSMOM, commodities | +0.91 | +0.21 | +0.70 | +2.13 | 0.033 |
| TSMOM, currencies | +0.73 | +0.22 | +0.51 | +1.57 | 0.116 |
| TSMOM, equity indices | +0.74 | +0.17 | +0.57 | +1.74 | 0.082 |
| TSMOM, fixed income | +0.74 | +0.34 | +0.40 | +1.24 | 0.214 |
| UMD | +0.53 | +0.28 | +0.25 | +1.17 | 0.240 |

Every asset class moves the same way and none of the four sub-factors is
significant on its own; only the combined TSMOM is. UMD's drop is not
distinguishable from noise at all.

And UMD supplies its own counterweight:

| decade | 1930s | 1940s | 1950s | 1960s | 1970s | 1980s | 1990s | 2000s | 2010s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **UMD** | **-0.01** | +0.70 | +1.36 | +1.17 | +0.75 | +0.73 | +1.21 | **+0.04** | **+0.29** |
| **TSMOM** | | | | | | +1.64* | +1.61 | +1.13 | +0.46 |

*\*partial decade, 60 months.*

UMD scored **-0.01 across the whole of the 1930s** -- the momentum crash -- and
then **+1.36 across the 1950s**. A weak decade is not new and is not evidence
an effect has gone. It is evidence that decades are short. `tests/test_decay.py`
pins that 1930s number precisely so this section cannot be read as an obituary.

### The break point had to be chosen before looking, and it shows

I first wrote the test as "neither factor clears its floor since 2000". It
**failed**. TSMOM since 2000 scores **+0.674 against a floor of 0.546** and
clears comfortably: its 2000s were a good decade (+1.13) and the weakness is
confined to the 2010s. Cutting at 2010 instead gives +0.402 against 0.693,
which would have made the stronger claim work -- by fitting the break point to
the answer.

So the tables above use the publication dates and nothing else. The weaker,
honest version of the claim is the one that survives a cut chosen in advance.

### Is it the world, or is it my code?

Everything above tests the **published** factor returns. A null result there is
consistent with two very different stories -- the effect is gone, or this
project's implementation of it never worked -- and section 21 as first written
could not tell them apart. That gap is load-bearing, because every negative
result in FINDINGS 16-20 depends on which story is true.

`scripts/signals_on_history.py` closes it. It takes `signals.tsmom` and
`signals.xsmom` -- the exact functions the desk agents are built from,
unmodified -- and runs them on Ken French's **48 industry portfolios, 1,204
months from July 1926**. Different asset class, different era, fifteen times the
history of the crypto panel. Three specs, declared before running.

**The signals are computing momentum.** Over 1926-1992, this project's `xsmom`
on industry portfolios scores a raw annualised **+0.494**. Ken French's own UMD,
on individual stocks, scores **+0.533** over the same era. Two implementations,
two portfolio sets, **0.04 of Sharpe apart**. Whatever is wrong with the code,
it is not that it fails to measure the thing.

### The validation that failed its own standard

Then the project's own stack was pointed at it, and the first version of this
test turns out to have been **wrong in my favour**.

I had compared the **raw** annualised Sharpe to `minimum_detectable_sharpe` and
printed PASS. That is a weaker test than the product this repository sells. Run
through `verify.assess` instead -- de-smoothing, selection benchmark, deflated
Sharpe, the whole thing a stranger's track record gets -- the numbers move:

| spec, 1926-1992 | raw | lag-1 | de-smoothed | floor (1 spec) | floor (3 specs) |
|---|---:|---:|---:|---:|---:|
| `tsmom(12m, vol-scaled)` | +0.470 | +0.14 | **+0.433** | 0.344 ✓ | 0.448 ✗ |
| `tsmom(12m, sign-only)` | +0.459 | +0.14 | **+0.418** | 0.344 ✓ | 0.448 ✗ |
| `xsmom(12m, top/bottom 30%)` | +0.494 | +0.14 | **+0.433** | 0.344 ✓ | 0.448 ✗ |

Industry-portfolio momentum carries a **lag-1 autocorrelation of +0.143**, which
inflates a naively annualised Sharpe by 14%. Charged for the three specs that
were actually run -- the honest count -- all three land **just under** their
floor. `xsmom` misses by **0.015 of Sharpe**.

The autocorrelation is itself the explanation, and it is specific rather than
convenient. UMD's own lag-1 over the same era is **+0.085** and TSMOM's is
**+0.030**. Industry portfolios are 48 baskets of stocks, so they are more
persistent than the stock-level factor, and a signal built on them inherits
that. The de-smoothing is not punishing the signal; it is pricing a property of
the underlying portfolios.

So the verdict is **marginal, and it depends on the trial count**:

- charged for **one** spec, all three clear comfortably — ESTABLISHED;
- charged for **three**, all three fall short by 0.015 to 0.030 — NOT ESTABLISHED.

Three is the number that was run, so three is the number reported. Picking the
kinder count afterwards is the exact move this repository exists to refuse.

**That is the third time the tool has declined to endorse its own authors**,
after the market-making retraction of §15 and the drawdown rule of §19. This
one is the most uncomfortable, because the claim it refused was not a trading
result -- it was *the validation of the measuring instrument itself*, and I had
graded it on a lower standard than the one I sell.

The useful conclusion survives, in a weaker form than I first wrote it: the
implementation reproduces a century-old result to within 0.04 of raw Sharpe,
and then cannot confirm it to the standard this project applies to everyone
else. Which is, almost exactly, what the published factors do.

### What this means for the rest of the file

It does not rescue anything. No strategy in FINDINGS 1-20 becomes significant
because a factor in a journal was.

What it does is change the *interpretation* of twenty sections of negative
results. The natural reading of "we could not distinguish this from luck" is
that the measurement was too weak -- six years, one market, a Raspberry Pi.
The alternative reading is that the measurement was fine and the thing being
measured is, in the present era, close to the size of its own error bars. The
published factors cannot separate the two readings either, on a century of US
equities or forty years of global futures, before costs.

That is the most useful thing this project can say about its own conclusions,
and it took someone else's data to say it.

## 22. Pointing the tool at five funds that are actually sold

> **CORRECTED -- see §24.** The single ESTABLISHED verdict below, MTUM,
> holds only if fewer than three momentum strategies were ever tried:
> `breaking_trial_count` puts it at **3**. Read "1 of 5" as an artifact of
> auditing at one trial, not as a fund that cleared the bar.

Sections 15 to 21 audit two things: this project's own strategies, and paper
factor portfolios from the literature. Neither answers the question a buyer
asks first. **Does the tool discriminate, or does it just say no?** A verifier
that rejects every input is not a product, it is a wall, and nothing up to this
point rules that out -- every verdict in this file so far has been negative,
and the four positive ones in the calibration set were chosen because they were
known to be positive.

So the tool was pointed at five funds anyone can buy. Real money, real fees,
real execution, adjusted daily closes from Tiingo, audited from their monthly
returns with the trial count set to **one** -- the most generous reading
available, since none of these managers states how many strategies were tried.

| fund | months | years | ann. return | vol | Sharpe | de-smoothed | floor | years needed | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MTUM | 164 | 13.7 | +14.1% | 17.0% | +0.867 | **+0.905** | 0.760 | 9.7 | **ESTABLISHED** |
| DBMF | 91 | 7.6 | +9.1% | 11.0% | +0.846 | +0.764 | 1.023 | 13.5 | NOT ESTABLISHED |
| QMOM | 131 | 10.9 | +11.5% | 21.6% | +0.610 | +0.661 | 0.851 | 18.0 | NOT ESTABLISHED |
| KMLM | 72 | 6.0 | +6.1% | 12.8% | +0.528 | +0.458 | 1.152 | 37.5 | NOT ESTABLISHED |
| CTA | 57 | 4.8 | +6.2% | 18.0% | +0.424 | +0.473 | 1.297 | 35.1 | NOT ESTABLISHED |

**One of five clears its floor, and the four failures fail by very different
margins.** DBMF misses by 5.9 years of track record at a Sharpe that would
otherwise qualify; CTA misses by 30 years. That is discrimination, and it is
interpretable: the tool is reading length and volatility, not expressing a
prejudice. The wall hypothesis is refuted.

### Except the one that passes, passes for the wrong reason

MTUM is the fund that clears the bar. It is also **beta +0.99 to SPY**, and
over the same 164 months SPY's own Sharpe was **+0.967 against MTUM's +0.867**.
The fund that passed the audit is the market, slightly worse.

This is not a bug in the arithmetic. It is the arithmetic answering the
question it was asked, which was the wrong question. Every floor, benchmark and
haircut in `verify.py` tests whether a Sharpe can be distinguished from
**zero**. For a long-equity fund in a thirteen-year bull market that bar is
close to free, and clearing it says nothing a buyer wants to know.

So each fund was audited a second time, on its excess over SPY:

| fund | beta to SPY | SPY Sharpe, same span | excess Sharpe | years needed | verdict on the excess |
|---|---:|---:|---:|---:|---|
| MTUM | +0.99 | +0.967 | **+0.104** | **728** | NOT ESTABLISHED |
| QMOM | +1.12 | +0.993 | -0.113 | infinite | NOT ESTABLISHED |
| DBMF | -0.10 | +0.955 | -0.302 | infinite | NOT ESTABLISHED |
| KMLM | -0.31 | +0.895 | -0.278 | infinite | NOT ESTABLISHED |
| CTA | -0.20 | +0.793 | -0.196 | infinite | NOT ESTABLISHED |

**Nought of five.** MTUM would need 728 years to establish its excess over the
index it is built from. The other four have negative excess Sharpes, so no
amount of track record would do it -- "infinite" here is not a rounding
artefact, it is what `years_to_confirm` returns when the point estimate has
the wrong sign.

Two readings, and both are fair. The managed-futures funds (DBMF, KMLM, CTA)
carry *negative* beta, so SPY is the wrong benchmark for them: they are sold as
diversifiers, and losing to equities in an equity bull market is the product
working as described, not failing. The momentum funds (MTUM, QMOM) carry beta
near one, and for those SPY is exactly the right benchmark and the result
stands as written.

### What this changed in the product

The benchmark leg did not exist before this experiment. The report had one
verdict, and that verdict was the easy one. It now has two, and where a
benchmark is not supplied the page says in its own body that it is answering
the easier of the two questions. That is the single most useful thing running
the tool on real data produced, and it was produced by **five downloads and one
afternoon** -- which is the argument for doing it before writing another line
of search code.

The honest summary of this project's product, after 22 sections: it can tell
you that a track record is too short to prove its own claim, it can tell you
how much too short, and it can now tell you whether the claim was against zero
or against something worth beating. It cannot tell you whether a strategy
works. Nothing can, from returns alone, and the file's position is that saying
so is the service.

```
python scripts/audit_etfs.py          # the table above, plus docs/audit/*.html
python scripts/build_audit.py --csv returns.csv --trials 40 --benchmark SPY
```


## 23. Was it arbitraged away, or did the regime change?

Section 21 establishes that neither momentum factor clears its own detection
floor since its paper was published. It does not establish why, and the file
was careful not to claim it did. But the obvious story -- it was published,
people read it, they traded it away -- is assumed far more often than it is
tested, and this project's whole posture is that an assumption nobody has tried
to break is not evidence.

It is testable, because **the capacity argument makes a prediction sharp enough
to be wrong.** Arbitrage is neither free nor uniform. Big-cap momentum is what
an institution can actually run at size: deep books, cheap borrow, an ETF
wrapper, billions of capacity. Small-cap momentum is capacity-constrained and
expensive to short, which is exactly why it is the harder one to compete away.

So if adoption drives the decay, the **big** leg must decay more than the
**small** leg. If a common regime drives it, both decay together.

Ken French publishes the six portfolios formed on size and prior 12-2 return,
monthly from 1927, free and unauthenticated. One download settles it. The split
is the publication date, the same one section 21 fixed in advance.

| leg | months pre / post | Sharpe to 1992 | Sharpe since 1993 | decay | z | p |
|---|---|---:|---:|---:|---:|---:|
| small caps | 792 / 406 | +0.623 | +0.388 | +0.235 | +1.11 | 0.268 |
| big caps | 792 / 406 | +0.411 | +0.163 | +0.248 | +1.17 | 0.242 |
| UMD (both) | 792 / 406 | +0.537 | +0.284 | +0.253 | +1.19 | 0.234 |

**Difference-in-differences: +0.012, se 0.300, z = +0.04, p = 0.97.**

The two legs decay by the *same amount*, to three decimal places of a figure
whose standard error is 0.3. There is no differential. The capacity channel
predicts one and there is none, so **capacity is not the channel** -- or if it
is, it acts identically on a leg that is easy to arbitrage and one that is not,
which is not what the word means.

### The decade table says something stronger

| decade | small | big |
|---|---:|---:|
| 1930s | -0.05 | +0.03 |
| 1940s | +0.76 | +0.52 |
| 1950s | +1.26 | +1.24 |
| 1960s | +1.29 | +0.91 |
| 1970s | +0.81 | +0.61 |
| **1980s** | **+1.55** | **+0.14** |
| **1990s** | **+1.85** | **+0.62** |
| 2000s | +0.03 | +0.05 |
| 2010s | +0.44 | +0.14 |
| 2020s | +0.43 | -0.05 |

**Big-cap momentum was already weak in the 1980s and 1990s** -- +0.14 and
+0.62 -- while the small leg was at its strongest in a century, +1.55 and
+1.85. The arbitrageable leg was mediocre *before* the paper and the
hard-to-arbitrage leg was excellent. That ordering is the opposite of what an
adoption story needs, and it is visible without any statistics at all.

What killed both legs was the **2000s**: +0.03 and +0.05, in the same decade,
in buckets with nothing in common but the calendar. Two capacity regimes
failing simultaneously is a regime story, not an arbitrage story.

### What this does and does not settle

It settles that **the standard capacity argument does not fit these returns.**
That is worth having, because it is the explanation everyone reaches for first,
including this file's author until the test was run.

It does not settle the cause. A uniform decay is consistent with a macro regime
-- the dispersion that cross-sectional momentum feeds on has been lower since
2000 -- and it is also consistent with an adoption that happened everywhere at
once and respected no capacity constraint, which is a weaker version of the
same story but not an impossible one. Separating those needs something this
project does not have: assets under management in trend-following and
factor strategies, by year, against the decay. That remains open.

And it does not change the verdict. Whether momentum decayed because it was
arbitraged or because the weather changed, the post-publication sample still
cannot prove its own claim, and the product's sentence is unaffected: *your
track record is too short to establish what it asserts.* That sentence never
needed a mechanism, which is most of why it is the thing worth selling.

```
python scripts/decay_cause.py         # the tables above
```


## 24. The trial count nobody can check, and the number that replaces it

Section 22 audits five live funds at a trial count of **one**, and calls that
"the most generous reading available". Generous was doing a lot of work in that
sentence. This section measures how much, and then stops needing the number
at all.

### The five funds are survivors, and the filter is measurable

A fund you can buy today has already passed a test: it did not close. Tiingo
publishes first and last trading dates for every instrument it covers,
delisted ones included, so for once the filter can be counted rather than
waved at. US-listed ETFs, by launch year:

| cohort | launched | still trading | delisted | survival |
|---|---:|---:|---:|---:|
| 2012 | 175 | 94 | 81 | 53.7% |
| **2013** (MTUM) | **172** | **100** | **72** | **58.1%** |
| 2014 | 213 | 102 | 111 | 47.9% |
| 2015 | 259 | 107 | 152 | 41.3% |
| **2016** (QMOM) | **363** | **127** | **236** | **35.0%** |
| 2019 (DBMF) | 248 | 157 | 91 | 63.3% |
| 2020 (KMLM) | 316 | 209 | 107 | 66.1% |
| 2022 (CTA) | 430 | 302 | 128 | 70.2% |

Since 2010, **7,032 US ETFs launched and 1,963 are already gone -- 28%.**
QMOM's 2016 cohort lost **65%** of its members. Recent cohorts look healthier
only because they have had less time to fail.

One limitation, stated rather than buried: Tiingo's delisting coverage begins
2010-01-08, so funds that died before then are absent from the file entirely
and pre-2010 cohorts are reported but never quoted. `etf_survival` flags them
`truncated` so the caller cannot use them by accident.

This does not yield a trial count. The cohort is all ETFs, not all momentum
strategies, and the honest statement is only directional: **the count is not
one, and the floor in section 22 assumed it was.**

### So ask the dual question instead

The trial count is the one input a client supplies that nobody can verify, and
every figure in the report scales with it. Arguing about the value is a losing
game. But the floor rises monotonically with the count, so the question has a
dual that needs no guessing:

**How many trials would this verdict survive?**

`verify.breaking_trial_count` is the smallest trial count whose floor exceeds
the de-smoothed claim. On the five funds, and on two records whose answers the
literature has settled:

| record | span | de-smoothed Sharpe | verdict at 1 trial | breaks at |
|---|---:|---:|---|---:|
| **MTUM** | 13.7y | +0.905 | ESTABLISHED | **3** |
| DBMF | 7.6y | +0.764 | NOT ESTABLISHED | — |
| QMOM | 10.9y | +0.661 | NOT ESTABLISHED | — |
| KMLM | 6.0y | +0.458 | NOT ESTABLISHED | — |
| CTA | 4.8y | +0.473 | NOT ESTABLISHED | — |
| UMD, to 1992 | 66.0y | +0.537 | ESTABLISHED | **10** |
| AQR TSMOM, to 2011 | 27.0y | +1.306 | ESTABLISHED | **16,421** |

**MTUM breaks at three.** The single fund that cleared its floor in section 22
does so only if fewer than three momentum strategies were ever tried, in an
industry whose 2013 cohort alone launched 172 funds and buried 72 of them. That
verdict was never robust; auditing at one trial simply did not show it.

### The number that makes the point

**66 years of UMD break at 10 trials. 27 years of TSMOM survive past 16,000.**

The shorter record is the far more robust one, by three orders of magnitude,
because robustness is not length -- it is the size of the effect relative to
what the length could detect. UMD's +0.537 over 66 years sits only just above
its own floor, so a handful of trials pushes the floor past it. TSMOM's +1.306
over 27 years sits far above, so thousands do not.

An audit at one trial calls both ESTABLISHED and says nothing further. These
are not the same object and a buyer should not be shown the same word for both.

### What this changed in the product

Every report now carries the breaking count beside its verdict, with those two
published records as the scale. It costs no new input -- the client supplies
nothing extra, and the figure is derived from the returns they already gave.

Three sections in a row have now moved the product by pointing it at data
rather than by improving its arithmetic: section 21 gave it a calibration,
section 22 gave it the benchmark leg, and section 24 gives it this. The
arithmetic in `verify.py` has not changed since section 16.

```
python scripts/survivorship.py        # the tables above
```


## 25. The "act as a senior quant at Citadel" prompts, measured

A carousel of prompts circulates widely: *act as a senior equity analyst at
Goldman Sachs*, *a VP-level banker at Morgan Stanley*, *a risk analyst at
Bridgewater*, *a quantitative trader at Citadel*. Each asks for a long list of
professional-sounding outputs and promises Wall Street research for free. Nine
were transcribed and put to this file's standard.

### Seven of the nine cannot be tested here, and two of those are not claims

| prompt | what it asks for | testable here? |
|---|---|---|
| 01 Goldman screener | P/E vs sector, revenue growth, debt/equity, payout | no — needs fundamentals |
| 02 Morgan Stanley DCF | 5-year projections, WACC, terminal value | no — needs fundamentals |
| 04 JPMorgan earnings | consensus EPS, segment revenue, options-implied move | no — needs consensus data |
| 07 Harvard dividends | payout ratios, dividend growth, DRIP | no — needs fundamentals |
| 08 Bain competitive | market share, moats, R&D, SWOT | no — needs fundamentals |
| 03 Bridgewater risk | correlation, concentration, stress test | **not a return claim** |
| 05 BlackRock portfolio | allocation, rebalancing, tax | **not a return claim** |
| **06 Citadel technical** | **MAs, RSI, MACD, Bollinger, support/resistance** | **yes** |
| **09 Renaissance patterns** | **best months, day-of-week effects** | **yes** |

Prompts 03 and 05 deserve their own row rather than a complaint: a risk report
and an allocation are useful things that make no assertion about future
returns, so there is nothing for a detection floor to test. Only two of the
nine assert an edge.

### Prompt 06 is a search space, and it does not say so

It asks for moving averages at 50, 100 and 200 days, RSI, MACD, Bollinger
Bands, Fibonacci levels, support and resistance, volume and chart patterns,
then for "ideal entry price, stop-loss and profit target" and "a confidence
rating from strong sell to strong buy". Enumerate the textbook parameters of
only the mechanical ones -- six moving-average pairs long-only and long/short,
three RSI windows by three threshold pairs by both directions, three MACD
settings, three Bollinger windows by three widths by both directions, three
Donchian lengths -- and the space is **54 rules**. All 54 are in
`signal_or_noise/indicators.py`, declared in full before anything was run.

On 2,526 daily bars of 45 crypto perpetuals, at the desk's own 7bp round trip:

| | |
|---|---:|
| rules evaluated | 54 |
| effective independent trials (Li & Ji) | 21.0 |
| best rule | `rsi_trend(14, 20/80)` |
| **its Sharpe** | **+0.630** |
| **best of 54 pure-noise rules would score** | **+0.876** |
| median rule | +0.221 |
| rules with positive Sharpe | 31 of 54 |

**The winner is worse than noise.** Not worse than a benchmark, worse than the
best of 54 random strategies on the same 6.9 years. Charged for the 54 rules
actually tried, the deflated Sharpe is 0.259 and the Bonferroni haircut takes
**100% of the claim**: +0.63 becomes 0.00. The detection floor at that trial
count is 1.942 and would need 65.6 years.

Running it with costs set to zero does not rescue it -- +0.780, still under the
+0.876 noise line -- but it does something more interesting. **It changes the
winner**, from `rsi_trend(14, 20/80)` to `bb_breakout(20, 1.5)`. The rule a
report would lead with is not stable to a seven-basis-point change in the fee.

### On 22 years of ETFs it beats noise, and loses to doing nothing

The same 54 rules on 23 ETFs, 2005 to 2026, is a fairer test: a longer sample
and a calmer market. Here the best rule, `ma_cross(50, 100, long-only)`, scores
**+0.719 against a noise benchmark of +0.492**. It clears the selection
benchmark, which nothing in the crypto run did.

Then section 22's question, asked again:

| over the common window | Sharpe |
|---|---:|
| `ma_cross(50,100,long-only)` -- best of 54 | +0.598 |
| equal-weight buy and hold of the same 23 ETFs | **+0.629** |
| SPY alone | +0.621 |
| **excess over buy and hold** | **-0.066** |

**The best of 54 technical rules loses to holding the same assets and doing
nothing**, over 21.9 years, with a beta of +0.61 to that basket. It is a
long-only trend filter in a long bull market, which is the §22 trap exactly:
it was never being measured against anything worth beating.

One more thing the cost column says. With the 7bp round trip the **median** of
the 54 rules scores **-0.703** and only 17 of 54 are positive; at zero cost the
median is +0.127 and 34 of 54 are positive. **Costs flip the majority of the
indicator zoo from positive to negative.** Whatever these rules are measuring,
friction is a larger term than signal.

### Prompt 09, in one line

"Best and worst months historically" and "day-of-week performance patterns" are
19 declared tests on one series. The largest absolute t-statistic across all 19
is **1.84**; the Bonferroni threshold at 5% is **3.01**. The strongest calendar
effect in the data -- the one a report would open with -- does not survive the
correction the report would not apply.

### What this is and is not

It is not a claim that an LLM cannot analyse a market. Prompts 03 and 05 ask
for genuinely useful work, and prompts 01, 02, 04, 07 and 08 might well produce
sound research given data this project does not have.

It is a claim about the two that assert an edge: **the prompts hand the model a
search space and ask it to report the best thing it finds, with no mechanism
anywhere for counting what was searched.** That is the structure every negative
result in this file comes from, and sections 15 and 20 are this project making
the identical mistake on its own work -- twice, and expensively. The difference
is not sophistication. It is that the trial count was written down.

A report that ends in "confidence rating: strong buy" and never mentions how
many rules were considered is not research with a formatting problem. The
missing number is the whole of the inference.

```
python scripts/prompt_agents.py                     # crypto, 7bp
python scripts/prompt_agents.py --market tradfi     # 23 ETFs, 22 years
python scripts/prompt_agents.py --free              # costs off
```


## Reproducing

```
python scripts/breadth_test.py         # universe / holding-count test
python scripts/fixes_test.py           # 2x2 interest + rebalance band
python scripts/crossasset_test.py      # 30-day spec, cross-asset   (FAIL)
python scripts/crossasset_12m_test.py  # 12-month spec, cross-asset (FAIL)
python scripts/run_agent.py --status   # live paper account

python scripts/run_desk.py             # the supervisor over return streams
python scripts/run_desk_live.py --backfill   # six real accounts, replayed
python scripts/run_desk_live.py --tick       # catch up to the last complete bar
python scripts/run_desk_live.py --status     # what the six hold now
python scripts/verify_claim.py --demo        # the detection-floor panel
python scripts/build_desk_page.py            # docs/desk.html, from a live run
python scripts/build_carousel.py --shoot     # docs/carousel/slide-N.png
python scripts/build_carousel.py --theme neon --cached --shoot

python scripts/run_evolve.py --generations 12 --population 30
python scripts/run_evolve.py --fitness plateau --compare 8
python scripts/run_evolve.py --employ 6      # a desk, vs random and published
python scripts/run_evolve.py --exhaustive --out /tmp/all.parquet

python scripts/decay_test.py            # does momentum still exist?
python scripts/signals_on_history.py    # ...and is it the world or my code?

python scripts/risk_check.py           # layer 6: limits provably non-binding
python scripts/capacity_test.py        # layer 5: capacity curve by AUM
python scripts/construct_test.py       # layer 4: sizing methods      (FAIL)

python scripts/fetch_demog.py          # once: build the population cache
python scripts/claim_registry.py       # ALL published claims + BH-FDR
python scripts/macro_claims.py         # H1, H2 with robustness battery
python scripts/energy_claim.py         # H3a, H3b
python scripts/demographics_claim.py   # H4far, H4near
```

Macro data comes from FRED and ALFRED, which need **no API key**; Ken French's
industry portfolios and the UN WPP population file are likewise free and
unauthenticated. Only the cross-asset ETF tests need a Tiingo token.

Cross-asset tests need a Tiingo token at `~/.config/signal-or-noise/tiingo_token`.
Tiingo's free and Power tiers are personal-use only; commercial use
requires their Commercial plan.

`decay_test.py` needs no key either, but the AQR series are copyright
Moskowitz, Ooi & Pedersen and published by AQR for research use, so the
spreadsheet is cached under `data/aqr/` (gitignored) and never committed --
the same rule this repository applies to the course PDFs and the Tiingo
cache. AQR reconstructs the full history on each update, so the numbers in
section 21 are from one download, dated in the cache. Reading it needs the
optional `aqr` extra (`openpyxl`); nothing else in the project reads xlsx.

## 26. An agent count is a trial count

The "96 AI agents, one trading system" architectures circulating on social
media are carefully built. They have an intake layer that quarantines bad
ticks, a research cluster, a spec-and-code layer, a validation layer that
checks freshness and blocks duplicate signals, twelve hard risk limits, a
paper-first execution path, and twelve more agents watching the others for
dead jobs and slow loops.

Every one of those agents answers the same question: **did the machine do
what it was told?** None of them answers whether what it was told is true.
There is no agent in any of those diagrams that counts the search.

That omission is not cosmetic, because an agent that proposes strategies *is*
a trial generator. The best of many null strategies has a Sharpe well above
zero, so each agent added raises the score its eventual winner must post
before the result means anything -- and nothing in the architecture raises it.

### The overlap is measured, not assumed

Agents drawing on the same textbook propose the same bets, so n proposals are
worth fewer than n independent trials. Crediting them with that discount
*lowers* the bar, which is the charitable direction, so we measured it rather
than guessing: the 54 rules of section 25 were subsampled at a range of
sizes, with the effective trial count taken from the correlation eigenvalues
(Li & Ji) at each size, 200 draws each.

| k rules | 2 | 6 | 12 | 24 | 40 | 54 |
|---|---:|---:|---:|---:|---:|---:|
| effective trials | 2.00 | 4.60 | 7.69 | 12.54 | 17.29 | 21.00 |
| ratio | 1.00 | 0.77 | 0.64 | 0.52 | 0.43 | 0.39 |

The ratio falls but the count does not saturate inside the measured range.
Two fits, kept side by side rather than chosen between:

- through the origin, as the constraint M_eff(1) = 1 demands:
  **M_eff = k^0.792**, r² 0.985
- unconstrained: **M_eff = 1.265 · k^0.714**, r² 0.999

They disagree, and the disagreement is the finding's weak point: the measured
curve is flatter than any power law through (1, 1). The unconstrained fit
predicts fewer independent trials out at large k and so sets the lower bar,
which is why the headline uses it -- and why every published number is a
band, from that fit to no discount at all. **Everything past k = 54 is
extrapolation.**

### The bar, by headcount

Over a three-year research window, at ten proposals per agent:

| agents | proposals | independent | luck supplies | proof needs |
|---:|---:|---:|---|---|
| 1 | 10 | 7 | 0.80 – 0.91 | 2.42 – 2.53 |
| 4 | 40 | 18 | 1.07 – 1.26 | 2.69 – 2.88 |
| 12 | 120 | 39 | 1.26 – 1.50 | 2.88 – 3.12 |
| 48 | 480 | 104 | 1.47 – 1.75 | 3.09 – 3.37 |
| 96 | 960 | 171 | 1.57 – 1.87 | 3.19 – 3.49 |

A single strategy declared in advance needs **1.62** over the same window,
against a noise line of exactly zero.

### What the numbers say

**Three years is not enough for most claims even before the agents.** A
Sharpe of 1.0 or 1.5 over three years sits below its own detection floor at a
*single* trial. The agent count never enters the argument, because the
history was already too short to support the claim.

**A Sharpe of 3.0 -- an extraordinary claim -- breaks at 27 agents.** It
survives 69 independent trials, which is about 270 proposals. The systems in
question advertise 96 agents.

**The first agent is the expensive one.** Going from one declared strategy to
one agent trying ten ideas moves the bar from 1.62 to 2.42, a cost of 0.80
Sharpe. The next ninety-five agents together add 0.77. Search is punished
hardest at the start, which is exactly where it feels most innocent.

**Bar size does not enter.** Both curves scale with calendar time, not with
sampling frequency: at 38.6 independent trials over three years the noise
line is 1.2583 on hourly bars, 1.2583 on four-hourly, 1.2583 on daily and
1.2583 on equity daily. A system cannot lower its own detection floor by
quoting minute bars. `scripts/agent_count.py --check-invariance` prints it.

### What this does not say

It does not say the architecture is bad engineering. The quarantine, the
freshness gate, the duplicate guard, the reconcile step and the health
monitors are all things this project either has or should have, and the
monitoring layer in particular is better developed than ours.

It does not say those systems lose money. No track record was published, and
the posts label themselves illustrative. Nothing here is a measurement of
them; it is a measurement of what their published headcount would cost
*any* claim built that way.

And it does not exempt us. Sections 15 and 20 are this project making the
same mistake on its own work.

Code: `scripts/agent_count.py`. Chart and data: `docs/agent-count.html`,
`docs/agent-count.json`.
