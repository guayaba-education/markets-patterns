"""Shared helpers: statistics with explicit samples, drawdown groups, JSON cleaning.

All returns are in PERCENT (5.2 means +5.2%). S&P 500 is the price index (no dividends).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TOO_FEW = "too few cases"
MIN_N = 5


def iso(d) -> str:
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def clean(v, nd: int = 2):
    """Python float rounded, or None for missing/non-finite."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd)


def fwd_pct(arr, i: int, h: int):
    """Forward return in percent from position i over h observations (None if not yet known)."""
    j = i + h
    if i < 0 or j >= len(arr):
        return None
    return clean((arr[j] / arr[i] - 1.0) * 100.0)


def max_drawdown_pct(arr) -> float | None:
    arr = np.asarray(arr, float)
    if arr.size == 0:
        return None
    peak = np.maximum.accumulate(arr)
    return clean(((arr / peak) - 1.0).min() * 100.0)


def make_stats(values, dates, hit: bool = True, definition: str = "share of cases with value > 0") -> dict:
    """Sample statistics. The sample (n and dates) is always included.

    n < 5 -> label "too few cases" and no hit rate.
    """
    pairs = []
    for d, v in zip(dates, values):
        v = clean(v)
        if v is not None and d is not None:
            pairs.append((iso(d), v))
    n = len(pairs)
    out = {
        "n": n,
        "dates": [p[0] for p in pairs],
        "hit_rate": None,
        "median": None,
        "mean": None,
        "best": None,
        "worst": None,
        "label": None,
        "hit_definition": definition if hit else "not applicable",
    }
    if n == 0:
        out["label"] = "no cases"
        return out
    vals = np.array([p[1] for p in pairs])
    out["median"] = clean(np.median(vals))
    out["mean"] = clean(vals.mean())
    out["best"] = clean(vals.max())
    out["worst"] = clean(vals.min())
    if n < MIN_N:
        out["label"] = TOO_FEW
    elif hit:
        out["hit_rate"] = clean((vals > 0).mean(), 3)
    return out


def share(flags) -> dict:
    flags = [bool(f) for f in flags if f is not None]
    n = len(flags)
    if n == 0:
        return {"n": 0, "share": None, "label": "no cases"}
    if n < MIN_N:
        return {"n": n, "share": None, "label": TOO_FEW}
    return {"n": n, "share": clean(sum(flags) / n, 3), "label": None}


def fmt_stats(st: dict, unit: str = "%") -> str:
    """Short plain-English rendering of a stats dict."""
    if st["n"] == 0:
        return "no comparable cases"
    if st["label"] == TOO_FEW:
        return f"too few cases (n={st['n']}; median {st['median']:+.1f}{unit})"
    hr = f", hit rate {st['hit_rate']:.0%}" if st["hit_rate"] is not None else ""
    return f"median {st['median']:+.1f}{unit} (mean {st['mean']:+.1f}{unit}{hr}, n={st['n']})"


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def rank_among(today_value, past_values, what: str = "") -> dict | None:
    """Where today's value sits among past values, today included: 'weakest of 20', '3rd weakest of 20', 'strongest of 20'."""
    vals = [float(v) for v in past_values if v is not None]
    if today_value is None or not vals:
        return None
    k = 1 + sum(v < today_value for v in vals)      # 1 = weakest; ties rank above
    total = len(vals) + 1
    if k == 1:
        text = f"weakest of {total}"
    elif k == total:
        text = f"strongest of {total}"
    else:
        text = f"{ordinal(k)} weakest of {total}"
    return {"metric": what, "today": clean(today_value), "rank_from_weakest": k, "of": total, "text": text + " (today included)",
            "past_min": clean(min(vals)), "past_median": clean(float(np.median(vals))), "past_max": clean(max(vals))}


def pct_rank(arr, v) -> float | None:
    arr = np.asarray(arr, float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0 or v is None:
        return None
    return clean((arr <= v).mean() * 100.0, 1)


def dd_arrays(s: pd.Series):
    """close, running record, drawdown fraction, and the start index of each record-high group."""
    c = s.to_numpy(float)
    peak = np.maximum.accumulate(c)
    prev = np.concatenate([[-np.inf], peak[:-1]])
    newhigh = c > prev
    starts = np.flatnonzero(newhigh)
    ends = np.concatenate([starts[1:], [len(c)]])
    dd = c / peak - 1.0
    return c, peak, dd, starts, ends


def episode_starts(dates, gap_days: int):
    """First date of each cluster of signals; signals closer than gap_days to the previous one join its cluster."""
    out = []
    last = None
    for d in sorted(dates):
        if last is None or (d - last).days >= gap_days:
            out.append(d)
        last = d
    return out


def months_between(a, b) -> float:
    return clean((pd.Timestamp(b) - pd.Timestamp(a)).days / 30.4375, 1)


def asof_value(s: pd.Series, date):
    """Last observation on or before date (None if none)."""
    i = s.index.searchsorted(pd.Timestamp(date), side="right") - 1
    return None if i < 0 else float(s.iloc[i])


def block(id_, title, today, summary, stats, cases, method, sources, **extra) -> dict:
    b = {
        "id": id_,
        "title": title,
        "today": today,
        "summary": summary,
        "stats": stats,
        "cases": cases,
        "method": method,
        "sources": sources,
    }
    b.update(extra)
    return b


def sanitize(o):
    """Make an object JSON-safe: numpy -> python, NaN/inf -> None, Timestamps -> ISO dates."""
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, pd.Timestamp):
        return iso(o)
    return o
