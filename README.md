# signal-or-noise

A statistical audit of a paid online crypto course, and what was built on whatever survived it:
a decision console, a simulated paper-trading agent and a supervised "desk" of six agents.

The course teaches Elliott Wave counting, Fibonacci levels and a grid bot. Its claims are specific and
numeric, so they can be tested. They were tested against surrogate data, with the analysis written down
before the results, and with correction for the number of tests run. Most claims failed. The project's real
output is the method for telling a real effect from noise, and for defending that call when the answer is
"not established".

Start with `docs/pitch.html` (five minutes) and `FINDINGS.md` (the full report, with its retractions).

## What the testing found

| Claim | Verdict |
|---|---|
| Fibonacci levels | Retracements land **further** from them than in surrogate data: 31 of 36 configurations, z up to +6.9 |
| The grid strategy | Take-profit reached in **0 of 223** deployments; gating it on the "right" regime made it worse |
| "Wave 3 is never the shortest" | Violated 15.1% of the time in real data vs 15.5% in surrogates: the rule filters nothing |
| Alternation guideline | **Holds**, the one guideline with real support |
| Volatility targeting | **Robust**: maximum drawdown halved, −78.9% to −39.6% |
| 30-day momentum | Real in-sample but **unproven**: Hansen SPA p = 0.44 over 42 variants |
| Momentum, 1927–2026 | Published momentum factors clear their detection floor over the full record, but **not after their own paper was published** |
| Five liquid alternative funds | 1 of 5 clears its floor alone, 0 of 5 against SPY |
| An "act as a senior quant" prompt | The best of the 54 rules it implies scores +0.63 Sharpe, **below the best of 54 pure-noise rules (+0.88)** |

## How it works

- **Surrogates as the null.** Every pattern claim (pivots, Elliott counts, Fibonacci proximity) is measured on
  real prices and on surrogate series that keep the return distribution but destroy the structure. A claim only
  counts if real data beats the surrogates.
- **Pre-registered claim registry** with Benjamini–Hochberg FDR across all claims tested.
- **Overfitting checks for strategies:** Deflated Sharpe ratio, probability of backtest overfitting (CSCV),
  Hansen's SPA test, walk-forward, and an effective-number-of-trials estimate (Li & Ji eigenvalue method,
  borrowed from statistical genetics) to set the bar a winner must clear after a search.
- **Tests that guard against the harness lying:** causality (bar-by-bar replay equals batch), zero expected P&L
  on a driftless random walk, calibration on pure noise, and live/backtest parity of the console's book.
- **Decision console** (FastAPI + one HTML page, installable on a tablet): position sizing and costs shown with
  confidence, the direction signal shrunk to the size its own evidence supports, and a decay journal comparing
  live behaviour with the backtest.
- **Paper agents.** A simulated margin account ticked daily by a systemd timer, and a desk of six strategy
  agents under a supervisor that reviews and fires them. A small evolutionary search over agent "genomes" shows
  how quickly search manufactures false winners. On one held-out window the searched desk beat the published
  one by +17.5 points, but over six walk-forward windows the gain was +6.1 points at t = +1.61, which is not a result.
- **No order path.** There is no broker, no exchange API key and no code that submits an order. A fill is
  arithmetic on a JSON file.

## How to run

```bash
uv venv && uv pip install -e ".[dev]"
pytest -q                              # most tests run offline; some skip without market data
python scripts/build_panel.py          # downloads the public Binance archive (data.binance.vision) into data/
python -m app.server --port 8791       # console on http://127.0.0.1:8791
python scripts/run_claims.py           # re-run the course-claim tests
```

Market data is not in the repository: it is rebuilt from public archives (Binance, Ken French data library,
AQR). The cross-asset ETF tests need a free Tiingo token in `TIINGO_TOKEN` or
`~/.config/signal-or-noise/tiingo_token`.

## Context

Part of a home "agentic" system on a Raspberry Pi 4: the console and four scheduled jobs (weekly archive refresh; daily journal,
paper agent, desk) run as systemd user services, reached over Tailscale only, and the project is developed with
Claude Code agents that share a Markdown knowledge base. The code was written with Claude Code as the coding
agent, under my review: I chose the questions, the controls and what counts as a result, and checked the code
and the numbers.

## Built with

Python, numpy, pandas, scipy, pyarrow, FastAPI, uvicorn, pytest; vanilla JavaScript for the console and the
browser version of the verifier (`docs/poc.html`).

## Limitations

- About six years of daily data on one market (45 perpetual futures). Many questions cannot be settled on that
  record, and the reports say so rather than invent a verdict.
- Paper trading only, with modelled fees, slippage and funding; no real execution.
- The course material itself is not included (paid third-party content); claims are paraphrased in the code.
- Some pages in `docs/` link to companion pages that are not part of this public copy.
- Not investment advice.
