"""T10 Path analog finder."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from engine.common import block, clean, fmt_stats, fwd_pct, iso, make_stats

ID = "T10"
LABEL = "similar shape, not a forecast; the spread of outcomes matters more than the average"
TITLE = f"Path analogs ({LABEL})"
NEEDS = ["sp500"]
WINDOWS = [60, 120]
HORIZONS = [21, 63]
TOP = 10


def _spread(vals):
    v = np.array([x for x in vals if x is not None], float)
    if v.size == 0:
        return None
    q = np.percentile(v, [0, 25, 50, 75, 100])
    return {"n": int(v.size), "min": clean(q[0]), "p25": clean(q[1]), "median": clean(q[2]), "p75": clean(q[3]), "max": clean(q[4]),
            "std": clean(v.std())}


def matches(c, L, top=TOP, max_h=max(HORIZONS)):
    N = len(c)
    cur = c[-L:] / c[-L] - 1.0
    last_end = min(N - L - 1, N - 1 - max_h)  # no overlap with the current window, outcomes already known
    if last_end < L - 1:
        return []
    W = sliding_window_view(c, L)[: last_end - L + 2]
    X = W / W[:, :1] - 1.0
    Xc = X - X.mean(axis=1, keepdims=True)
    y = cur - cur.mean()
    den = np.sqrt((Xc ** 2).sum(axis=1)) * np.sqrt((y ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (Xc @ y) / den
    order = np.argsort(-np.nan_to_num(corr, nan=-2))
    chosen = []
    for k in order:
        if not np.isfinite(corr[k]):
            continue
        if all(abs(k - j) >= L for j in chosen):
            chosen.append(int(k))
        if len(chosen) == top:
            break
    return [(k, float(corr[k])) for k in chosen]  # k = window start position


def compute(D):
    s = D["sp500"]
    c = s.to_numpy(float)
    idx = s.index
    cases, by_h, spread = [], {}, {}
    for L in WINDOWS:
        ms = matches(c, L)
        rows = []
        for k, r in ms:
            e = k + L - 1
            row = {"date": iso(idx[e]), "start_date": iso(idx[k]), "window_days": L, "correlation": clean(r, 3),
                   "window_return_pct": clean((c[e] / c[k] - 1) * 100)}
            for h in HORIZONS:
                row[f"fwd_{h}d"] = fwd_pct(c, e, h)
            rows.append(row)
        cases += rows
        for h in HORIZONS:
            key = f"{L}d_window_fwd_{h}d"
            by_h[key] = make_stats([x[f"fwd_{h}d"] for x in rows], [x["date"] for x in rows])
            spread[key] = _spread([x[f"fwd_{h}d"] for x in rows])
    primary = by_h["60d_window_fwd_63d"]
    today = {"asof": iso(idx[-1]), "label": LABEL,
             "windows": {str(L): {"start_date": iso(idx[-L]), "return_pct": clean((c[-1] / c[-L] - 1) * 100)} for L in WINDOWS}}
    s60, s120 = spread["60d_window_fwd_63d"], spread["120d_window_fwd_63d"]
    summary = (f"Path analogs ({LABEL}): the 10 closest non-overlapping 60-day shapes were followed by 63-day returns from "
               f"{s60['min']:+.1f}% to {s60['max']:+.1f}% (median {s60['median']:+.1f}%); for 120-day shapes "
               f"{s120['min']:+.1f}% to {s120['max']:+.1f}% (median {s120['median']:+.1f}%).")
    method = ("Each window is the last 60 (or 120) closes divided by its first close, minus 1 (a normalized % path). It is correlated (Pearson) with every "
              "window of the same length since 1950 that ends at least that many days before today (no overlap) and whose next 63 days are already known. "
              "Matches are taken best first, skipping any that overlap one already chosen, until 10 are found. Outcomes are S&P price returns over 21 "
              "and 63 trading days after the matched window's last close. The first column of 'stats' is the 60-day window / 63-day outcome. "
              "Shape correlation ignores the size of moves, so matches can differ a lot in volatility.")
    return block(ID, TITLE, today, summary, primary, cases, method, ["S&P 500 daily close (price index)"],
                 stats_by_horizon=by_h, extra={"outcome_spread": spread, "caveat": LABEL})
