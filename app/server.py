"""Local decision console. Reads market data; never places an order.

    python -m app.server                  then open http://127.0.0.1:8765
    python -m app.server --port 8791      if 8765 is taken (or SIGNAL_OR_NOISE_PORT)

There are no API keys anywhere in this codebase and no code path that submits an
order. That is deliberate rather than unfinished: the strategy this tool runs has
a Hansen SPA p of 0.44, meaning we cannot rule out that its edge is luck.
Automating it would be the same mistake the audited course made, with better
statistics attached.
"""

from __future__ import annotations

import errno
import pickle
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import agent, book, journal, live, paper, portfolio, sizing, universe

ROOT = Path(__file__).resolve().parent.parent
PANEL_PKL = ROOT / "data" / "_universe" / "panel_1d.pkl"
PAGE = Path(__file__).resolve().parent / "dashboard.html"
PWA = Path(__file__).resolve().parent / "pwa"   # manifest, icons, service worker: installable on the tablet
RETURNS_CSV = ROOT / "reports" / "strategies_returns.csv"

# The four the console plots by default: the best surviving momentum variant, its
# vol-targeted form, and the two BTC benchmarks that are the bar it has to clear.
# Chosen to show the actual finding -- that the gap is not distinguishable -- and
# not to flatter the strategy.
DEFAULT_CURVES = ("S1_tsmom_30_zscore", "S4_voltgt_S1_tsmom_30_vol",
                  "BM_btc_bh", "BM_btc_voltgt")
CURVE_LABELS = {
    "S1_tsmom_30_zscore": "Momentum 30d",
    "S4_voltgt_S1_tsmom_30_vol": "Momentum + vol target",
    "BM_btc_bh": "BTC buy & hold",
    "BM_btc_voltgt": "BTC vol-targeted",
}

app = FastAPI(title="signal_or_noise console", docs_url="/api/docs")
_PANEL: universe.Panel | None = None


def panel() -> universe.Panel:
    global _PANEL
    if _PANEL is None:
        if not PANEL_PKL.exists():
            raise HTTPException(503, f"panel not built: {PANEL_PKL}. Run the universe build first.")
        _PANEL = pickle.loads(PANEL_PKL.read_bytes())
    return _PANEL


def _clean(obj):
    """JSON cannot carry NaN or Inf; convert them to null rather than emitting
    invalid JSON that a browser silently fails to parse."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


@app.get("/manifest.webmanifest", include_in_schema=False)
def manifest() -> FileResponse:
    return FileResponse(PWA / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js", include_in_schema=False)
def service_worker() -> FileResponse:
    return FileResponse(PWA / "sw.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/icons/{name}", include_in_schema=False)
def icon(name: str) -> FileResponse:
    if name not in {"icon-192.png", "icon-512.png", "icon-maskable-512.png"}:
        raise HTTPException(404)
    return FileResponse(PWA / "icons" / name, media_type="image/png")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE.read_text(encoding="utf-8")


# Everything this project has published, served by the console itself.
#
# These pages used to be reachable only from a `python -m http.server` started
# by hand: they went away at every reboot and were never on the tablet, which
# is the one device the console is installed on. Mounting them here is
# read-only -- StaticFiles serves bytes and resolves nothing outside DOCS --
# and it costs the console no new capability. There is still no order path.
DOCS = ROOT / "docs"
if DOCS.is_dir():
    app.mount("/library", StaticFiles(directory=DOCS, html=True), name="library")


@app.get("/api/book")
def api_book(equity: float = 10_000.0, top_n: int = 25, leverage: float = 1.0,
             conviction: float | None = None, live_data: bool = True) -> JSONResponse:
    bk = book.build_book(panel(), equity=equity, top_n=top_n, leverage=leverage,
                         conviction=conviction, use_live=live_data)
    return JSONResponse(_clean(bk.as_dict()))


@app.get("/api/regime")
def api_regime(symbol: str = "BTCUSDT", interval: str = "4h") -> JSONResponse:
    return JSONResponse(_clean(book.regime_panel(symbol, interval)))


@app.get("/api/size")
def api_size(symbol: str, direction: int, entry: float, stop: float,
             equity: float = 10_000.0, risk_pct: float = 0.01, leverage: float = 1.0,
             hold_days: int = 30, thesis: str = "momentum") -> JSONResponse:
    try:
        t = sizing.size_trade(symbol, direction, entry, stop, equity=equity,
                              risk_pct=risk_pct, leverage=leverage,
                              hold_days=hold_days, thesis=thesis)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return JSONResponse(_clean(t.as_dict()))


@app.get("/api/journal")
def api_journal() -> JSONResponse:
    eq = journal.equity_curve()
    return JSONResponse(_clean({
        "decay": journal.decay_report(),
        "entries": len(journal.load_raw()),
        "equity": [{"date": d.strftime("%Y-%m-%d"), "value": float(v)} for d, v in eq.items()],
    }))


@app.post("/api/journal/record")
def api_record(equity: float = 10_000.0, top_n: int = 25,
               conviction: float | None = None, note: str = "") -> JSONResponse:
    """Record today's book before its outcome is known.

    Recording ahead of the outcome is what makes the journal evidence rather
    than recollection.
    """
    bk = book.build_book(panel(), equity=equity, top_n=top_n, conviction=conviction)
    journal.record(journal.from_book(bk, note))
    return JSONResponse(_clean({"recorded": pd.Timestamp(bk.asof).strftime("%Y-%m-%d"),
                                "positions": len([p for p in bk.positions if abs(p.weight) > 1e-9])}))


@app.get("/api/agent")
def api_agent(fills: int = 25) -> JSONResponse:
    """State of the autonomous paper account: what it holds and what it did.

    This is a forward record of an account that carried positions, not a
    backtest -- every point came from agent.tick executing a rebalance into
    signal_or_noise.paper with fees, slippage and funding charged. Points replayed
    from the archive to give the account a track record are marked
    mode="replay" and stay distinguishable from live ones.

    No broker, no key, no order: a fill here is arithmetic on a JSON file.
    """
    a = paper.load()
    eq = a.equity()
    pos = []
    for sym, lot in sorted(a.positions.items(), key=lambda kv: -abs(kv[1].qty * a.marks.get(kv[0], kv[1].entry))):
        mark = a.marks.get(sym, lot.entry)
        notional = lot.qty * mark
        pos.append({
            "symbol": sym, "qty": lot.qty, "entry": lot.entry, "mark": mark,
            "notional": notional, "weight": (notional / eq) if eq else 0.0,
            "side": "long" if lot.qty > 0 else "short",
            "unrealised": lot.qty * (mark - lot.entry),
        })
    live_pts = [h for h in a.history if h.get("mode") == "live"]
    return JSONResponse(_clean({
        "paper": True,
        "initial": a.initial,
        "equity": eq,
        "realised": a.realised,
        "unrealised": a.unrealised(),
        "pnl": eq - a.initial,
        "pnl_pct": (eq / a.initial - 1.0) if a.initial else 0.0,
        "fees_paid": a.fees_paid,
        "funding_paid": a.funding_paid,
        "gross": a.gross_exposure(),
        "net": a.net_exposure(),
        "ticks": a.ticks,
        "started": a.started,
        "last_tick": a.last_tick,
        "live_days": len(live_pts),
        "replay_days": len(a.history) - len(live_pts),
        "positions": pos,
        "history": a.history,
        "fills": a.fills[-fills:][::-1],
    }))


@app.post("/api/agent/tick")
def api_agent_tick(force: bool = False) -> JSONResponse:
    """Advance the paper account by one day, now, instead of waiting for the timer."""
    a = paper.load()
    try:
        r = agent.tick(a, panel(), force=force)
    except agent.TickRefused as e:
        raise HTTPException(409, str(e))
    a.save()
    return JSONResponse(_clean(r))


@app.get("/api/curves")
def api_curves(names: str = "", max_points: int = 0) -> JSONResponse:
    """Simulated equity and drawdown from the audit's stored return series.

    The backtest was run and its per-day returns kept, but nothing served them,
    so the only way to see the simulation was to read a CSV as text. Scored with
    portfolio.metrics_from_returns, which reproduces reports/strategies.csv
    exactly -- a chart disagreeing with the report it draws from would be worse
    than no chart.

    These end where the audit ran (2026-07-31) and are a *simulation*, not a
    record of trades placed. The live paper track is /api/journal, kept separate
    on purpose: splicing a backtest onto a forward record is how a curve starts
    claiming more than it earned.
    """
    if not RETURNS_CSV.exists():
        raise HTTPException(503, f"no stored returns: {RETURNS_CSV}. Run scripts/run_strategies.py.")
    df = pd.read_csv(RETURNS_CSV, index_col=0, parse_dates=True).sort_index()

    wanted = [n.strip() for n in names.split(",") if n.strip()] or list(DEFAULT_CURVES)
    missing = [n for n in wanted if n not in df.columns]
    if missing:
        raise HTTPException(404, f"unknown series: {', '.join(missing)}")

    idx = df.index
    stride = 1
    if max_points and len(idx) > max_points:
        # Only ever thins the *line*; stats below are always computed on every
        # row, so a subsampled chart cannot quietly understate a drawdown.
        stride = (len(idx) // max_points) + 1

    series = []
    for name in wanted:
        r = df[name].dropna()
        eq = (1.0 + r).cumprod()
        dd = eq / eq.cummax() - 1.0
        series.append({
            "name": name,
            "label": CURVE_LABELS.get(name, name),
            "benchmark": name.startswith("BM_"),
            "equity": [round(float(v), 6) for v in eq.values[::stride]],
            "drawdown": [round(float(v), 6) for v in dd.values[::stride]],
            "stats": {k: (None if v != v else v)
                      for k, v in portfolio.metrics_from_returns(r).items()},
        })

    return JSONResponse(_clean({
        "source": str(RETURNS_CSV.relative_to(ROOT)),
        "simulated": True,
        "ts": [d.strftime("%Y-%m-%d") for d in idx[::stride]],
        "span": {"start": idx[0].strftime("%Y-%m-%d"), "end": idx[-1].strftime("%Y-%m-%d"),
                 "days": int(len(idx))},
        "stride": stride,
        "available": sorted(df.columns),
        "series": series,
    }))


@app.get("/api/snapshot")
def api_snapshot(equity: float = 10_000.0, top_n: int = 25) -> JSONResponse:
    """Bake the current brief into a standalone HTML file.

    Static by necessity: a published Artifact's CSP blocks external hosts, so a
    shared page cannot poll Binance. The snapshot is a dated record, not a live
    view.
    """
    bk = book.build_book(panel(), equity=equity, top_n=top_n)
    reg = book.regime_panel()
    dec = journal.decay_report()
    out = ROOT / "reports" / f"brief-{pd.Timestamp(bk.asof).strftime('%Y-%m-%d')}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_render_snapshot(bk, reg, dec), encoding="utf-8")
    return JSONResponse({"written": str(out)})


def _render_snapshot(bk, reg, dec) -> str:
    rows = "".join(
        f"<tr><td>{p.symbol}</td><td class=n>{p.direction:+d}</td>"
        f"<td class=n>{p.momentum_z:+.3f}</td><td class=n>{p.realised_vol:.0%}</td>"
        f"<td class=n>{p.weight:+.3%}</td><td class=n>${p.notional:,.0f}</td>"
        f"<td class=n>${p.funding_cost_30d:+,.0f}</td></tr>"
        for p in bk.positions if abs(p.weight) > 1e-9
    ) or "<tr><td colspan=7>Flat: momentum is neutral across the universe.</td></tr>"

    warn = "".join(f"<li>{w}</li>" for w in bk.warnings)
    page = PAGE.read_text(encoding="utf-8")
    style = page.split("<style>")[1].split("</style>")[0] if "<style>" in page else ""

    return f"""<title>Trading Brief {pd.Timestamp(bk.asof).strftime('%Y-%m-%d')}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Spectral:wght@400;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{style}</style>
<div class="wrap">
  <header class="mast">
    <span class="eyebrow">Static snapshot &middot; not live</span>
    <h1>Trading Brief</h1>
    <p class="deck">{pd.Timestamp(bk.asof).strftime('%d %B %Y')} &middot;
       {bk.evidence.strategy} at {bk.conviction:.0%} conviction &middot;
       regime reads <strong>{reg.get('verdict','?')}</strong>.</p>
  </header>
  <section>
    <h2>Target book</h2>
    <div class="tscroll"><table>
      <thead><tr><th>Symbol</th><th class=n>Dir</th><th class=n>Mom</th><th class=n>Vol</th>
                 <th class=n>Weight</th><th class=n>Notional</th><th class=n>Funding 30d</th></tr></thead>
      <tbody>{rows}</tbody>
    </table></div>
    <p class="note">Gross {bk.gross:.1%} &middot; net {bk.net:+.1%} &middot;
       portfolio vol {bk.portfolio_vol:.1%} &middot; 30-day funding ${bk.funding_cost_30d:+,.0f}</p>
    <ul class="note">{warn}</ul>
  </section>
  <section>
    <h2>Evidence</h2>
    <p class="note">Sharpe {bk.evidence.sharpe_full:.3f} full sample, {bk.evidence.sharpe_oos:.3f}
       out-of-sample, against {bk.evidence.benchmark_sharpe:.3f} for {bk.evidence.benchmark}.
       Deflated Sharpe {bk.evidence.dsr:.2f}, Hansen SPA p {bk.evidence.spa_p:.2f} over
       {bk.evidence.n_trials} variants tried. Verdict: <strong>{bk.evidence.verdict}</strong> &mdash;
       which is why sizing runs at {bk.conviction:.0%}.</p>
    <p class="note">Live vs backtest: {dec.get('message', 'not enough history yet')}</p>
  </section>
</div>"""


def main() -> None:
    """Serve the console. Port is overridable because 8765 is a popular number.

    It was hardcoded, and on the machine this was recovered onto another app
    already held 8765 -- so `python -m app.server` died with EADDRINUSE while a
    curl to the documented URL answered 200 from that other app, which looks
    exactly like the console working.
    """
    import argparse
    import os

    import uvicorn

    ap = argparse.ArgumentParser(prog="python -m app.server", description=__doc__.split("\n")[0])
    ap.add_argument("--host", default=os.environ.get("SIGNAL_OR_NOISE_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("SIGNAL_OR_NOISE_PORT", "8765")))
    ap.add_argument("--log-level", default="warning")
    args = ap.parse_args()

    # Pre-flight the bind. uvicorn catches EADDRINUSE itself, logs it through its
    # own logger and returns normally -- so the process exits 0 with no console
    # serving, and a caller cannot tell success from failure. Checking first lets
    # us fail loudly and with a usable exit code.
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((args.host, args.port))
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            raise SystemExit(
                f"port {args.port} is already in use, so the console did not start.\n"
                f"  another port:  python -m app.server --port 8791   (or set SIGNAL_OR_NOISE_PORT)\n"
                f"  what holds it: ss -lptn 'sport = :{args.port}'"
            ) from None
        raise
    finally:
        probe.close()

    print(f"console on http://{args.host}:{args.port}  (reads market data; never trades)",
          flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
