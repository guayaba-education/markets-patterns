"""Nightly engine: download -> compute all blocks -> write out/patterns.json, out/SUMMARY.md, out/history/.

    python -m engine.run              # download (with cache fallback) and compute
    python -m engine.run --no-fetch   # compute from data/cache only
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime, time as dtime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from engine import data as datamod
from engine.common import iso, sanitize
from engine.nyse import is_trading_day
from patterns import MODULES

ROOT = Path(__file__).resolve().parent.parent
SOURCE_ORDER = ["sp500", "vix"] + datamod.FRED_IDS


def _reason(names, status):
    return "; ".join(f"{n}: {status.get(n, {}).get('reason') or 'no data'}" for n in names)


def build(data, status, prev=None, now=None, today_ny=None):
    now = now or datetime.now(timezone.utc)
    today_ny = today_ny or now.astimezone(ZoneInfo("America/New_York")).date()
    prev_blocks = {b["id"]: b for b in (prev or {}).get("blocks", [])}
    stale, blocks = [], []
    D = dict(data)
    D["_sources"] = {n: st["detail"] for n, st in status.items()}
    D["_stale"] = {n: st["reason"] for n, st in status.items() if not st["ok"] and st["reason"]}
    for mod in MODULES:
        failed = [n for n in mod.NEEDS if not status.get(n, {}).get("ok")]
        partial = getattr(mod, "PARTIAL_OK", False)
        old = prev_blocks.get(mod.ID)
        blk = None
        if failed and not partial:
            why = _reason(failed, status)
            if old is not None:
                blk = copy.deepcopy(old)
                blk["stale"] = f"download failed ({why}); showing previous output"
                stale.append({"block": mod.ID, "reason": blk["stale"]})
                blocks.append(blk)
                continue
            msg = f"download failed ({why}); no previous output, computed from cache"
        else:
            msg = None
        missing = [n for n in mod.NEEDS if n not in D] if not partial else []
        try:
            if missing:
                raise KeyError(f"no data available for {', '.join(missing)}")
            blk = mod.compute(D)
            blk["stale"] = msg
            if msg:
                stale.append({"block": mod.ID, "reason": msg})
            if partial and failed:
                note = f"download failed for {', '.join(failed)}; cached values kept ({_reason(failed, status)})"
                blk["stale"] = note
                stale.append({"block": mod.ID, "reason": note})
        except Exception as e:  # noqa: BLE001 - one block must never fail the run
            why = f"computation failed: {type(e).__name__}: {e}"
            if old is not None:
                blk = copy.deepcopy(old)
                blk["stale"] = f"{why}; showing previous output"
            else:
                blk = {"id": mod.ID, "title": mod.TITLE, "today": {}, "summary": f"unavailable: {why}",
                       "stats": None, "cases": [], "method": "", "sources": [], "stale": why}
            stale.append({"block": mod.ID, "reason": blk["stale"]})
        blocks.append(blk)
    asof = {n: iso(D[n].dropna().index[-1]) for n in SOURCE_ORDER if n in D and len(D[n].dropna())}
    sp = asof.get("sp500")
    if sp != today_ny.isoformat():
        stale.append({"block": "sp500", "reason": "sp500 not updated for today",
                      "detail": f"latest bar {sp}, today (New York) {today_ny.isoformat()}; data not posted yet, weekend, or holiday"})
    if not status["sp500"]["ok"]:
        stale.append({"block": "sp500", "reason": f"download failed; using cache: {status['sp500']['reason']}"})
    return sanitize({
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_asof": asof,
        "stale": stale,
        "sources_used": {n: {"source": status[n].get("source"), "detail": status[n]["detail"], "data_asof": asof.get(n)}
                         for n in ("sp500", "vix") if n in status},
        "source_log": {n: st["detail"] if st["ok"] else f"FAILED: {st['reason']}" for n, st in status.items() if n != "fedtarget"},
        "blocks": blocks,
    })


def summary_md(out):
    lines = [f"# Market pattern summary", "", f"S&P 500 data as of **{out['data_asof'].get('sp500')}**; generated {out['generated_at']}. "
             "Numbers only: historical frequencies, never advice. Returns are S&P 500 price returns in percent.", ""]
    for b in out["blocks"]:
        n = (b.get("stats") or {}).get("n")
        flag = " ⚠ stale" if b.get("stale") else ""
        lines.append(f"- **{b['id']} {b['title']}** (n={n}){flag}: {b['summary']}")
        if b.get("hindsight_note"):
            lines.append(f"  - HINDSIGHT FLAG: {b['hindsight_note']}")
    su = out.get("sources_used") or {}
    if su:
        lines += ["", "Sources used: " + "; ".join(f"{k}: {v['detail']}" for k, v in su.items())]
    if out["stale"]:
        lines += ["", "## Stale / warnings", ""] + [f"- {s['block']}: {s['reason']}" for s in out["stale"]]
    return "\n".join(lines) + "\n"


def _strip(o):
    o = dict(o)
    o.pop("generated_at", None)
    return o


def write_outputs(out, out_dir: Path, prev=None):
    out_dir = Path(out_dir)
    (out_dir / "history").mkdir(parents=True, exist_ok=True)
    if prev is not None and _strip(prev) == _strip(out):
        return False  # nothing changed: keep the committed files byte-identical
    text = json.dumps(out, indent=1, allow_nan=False) + "\n"
    (out_dir / "patterns.json").write_text(text)
    (out_dir / "SUMMARY.md").write_text(summary_md(out))
    sp = out["data_asof"].get("sp500") or "unknown"
    (out_dir / "history" / f"{sp}.json").write_text(text)
    return True


RETRIES = 9            # extra tries after the first one
RETRY_WAIT = 20 * 60   # seconds between tries: 9 x 20 minutes = 3 hours
READY_AT = dtime(16, 20)  # New York time: before this, today's bar cannot exist yet


def sp500_is_current(data, today_ny) -> bool:
    s = data.get("sp500")
    return s is not None and len(s) > 0 and s.index[-1].date() >= today_ny


def should_wait(today_ny, now_ny) -> bool:
    """Wait for today's bar only on a trading day, after the close. Weekends, holidays and pre-close runs get one try."""
    return is_trading_day(today_ny) and now_ny.time() >= READY_AT


def acquire(cache_dir, fetch=datamod.http_get, sleep=time.sleep, now_fn=None, retries=RETRIES, wait=RETRY_WAIT, log=print):
    """Download everything; if today's S&P bar is missing on a trading day, wait 20 minutes and retry the same-day sources."""
    now_fn = now_fn or (lambda: datetime.now(timezone.utc))
    ny = ZoneInfo("America/New_York")
    data, status = datamod.load_all(cache_dir, fetch)
    tries = 0
    while True:
        now_ny = now_fn().astimezone(ny)
        today_ny = now_ny.date()
        if sp500_is_current(data, today_ny):
            break
        if not should_wait(today_ny, now_ny):
            log(f"S&P bar for {today_ny} not expected yet ({'not a trading day' if not is_trading_day(today_ny) else 'before the close'}); one try only")
            break
        if tries >= retries:
            log(f"S&P bar for {today_ny} still missing after {tries} retries; committing what we have")
            break
        tries += 1
        log(f"S&P bar for {today_ny} missing; waiting {wait // 60} minutes (retry {tries}/{retries})")
        sleep(wait)
        datamod.refresh_market(data, status, cache_dir, fetch)
    return data, status, tries


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true", help="use data/cache only")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    root = Path(a.root)
    prev = None
    pj = root / "out" / "patterns.json"
    if pj.exists():
        try:
            prev = json.loads(pj.read_text())
        except Exception:  # noqa: BLE001
            prev = None
    if a.no_fetch:
        data, status = datamod.load_cache_only(root / "data" / "cache")
        retries = 0
    else:
        data, status, retries = acquire(root / "data" / "cache")
    out = build(data, status, prev)
    if retries:
        out["retries_for_todays_bar"] = retries
    changed = write_outputs(out, root / "out", prev)
    print(f"sp500 as of {out['data_asof'].get('sp500')}; blocks={len(out['blocks'])}; stale={len(out['stale'])}; "
          f"{'written' if changed else 'unchanged'}")
    for s in out["stale"]:
        print("  stale:", s["block"], "-", s["reason"])
    for b in out["blocks"]:
        print(f"  {b['id']}: n={(b.get('stats') or {}).get('n')} {b['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
