"""T2 Retest after a correction low."""
import numpy as np

from engine.common import block, clean, dd_arrays, fmt_stats, iso, make_stats, share

ID = "T2"
TITLE = "Retest after a correction low"
NEEDS = ["sp500"]
WINDOWS = [10, 21, 63]
PRIMARY = 21
BOUNCE_FLOOR = 0.01   # a bounce smaller than 1% is not a bounce; also used when today sits at its low
RETEST_BAND = 0.01    # "retest" = a close within 1% above the low


def compute(D, bounce=None):
    """bounce: override today's bounce (fraction, e.g. 0.05); used by the look-ahead test."""
    s = D["sp500"]
    c, peak, dd, starts, ends = dd_arrays(s)
    N = len(c)
    a0 = starts[-1]
    low_i = a0 + int(np.argmin(c[a0:]))
    x_today = c[-1] / c[low_i] - 1.0
    if bounce is not None:
        x_today = float(bounce)
    x = max(x_today, BOUNCE_FLOOR)
    depth_now = dd[-1] * 100
    today = {
        "asof": iso(s.index[-1]), "drawdown_pct": clean(depth_now), "current_low_close": clean(c[low_i]),
        "current_low_date": iso(s.index[low_i]), "bounce_from_low_pct": clean(x_today * 100),
        "bounce_used_pct": clean(x * 100), "trading_days_since_low": int(N - 1 - low_i),
    }
    cases = []
    for a, b in zip(starts[:-1], ends[:-1]):
        seg = c[a:b]
        runmin = np.minimum.accumulate(seg)
        depth = runmin / seg[0] - 1.0  # known on each date: depth of the low reached so far
        ok = (depth <= -0.10) & (depth > -0.20) & (seg >= runmin * (1 + x))
        hits = np.flatnonzero(ok)
        if hits.size == 0:
            continue
        k = hits[0]
        t = a + k
        low = runmin[k]
        low_pos = a + int(np.flatnonzero(seg[:k + 1] == low)[0])
        case = {"date": iso(s.index[t]), "peak_date": iso(s.index[a]), "low_date": iso(s.index[low_pos]),
                "low_close": clean(low), "low_depth_pct": clean(depth[k] * 100),
                "bounce_at_case_pct": clean((seg[k] / low - 1) * 100)}
        for h in WINDOWS:
            if t + h < N:
                m = c[t + 1:t + h + 1].min()
                case[f"min_vs_low_{h}d_pct"] = clean((m / low - 1) * 100)
                case[f"undercut_{h}d"] = bool(m < low)
                case[f"retest_{h}d"] = bool(m <= low * (1 + RETEST_BAND))
            else:
                case[f"min_vs_low_{h}d_pct"] = case[f"undercut_{h}d"] = case[f"retest_{h}d"] = None
        cases.append(case)
    dates = [x["date"] for x in cases]
    by_h = {str(h): make_stats([x[f"min_vs_low_{h}d_pct"] for x in cases], dates,
                               definition="share of cases where the low held (window minimum stayed above the low)")
            for h in WINDOWS}
    stats = dict(by_h[str(PRIMARY)], horizon_days=PRIMARY)
    sh = {str(h): {"undercut": share([x[f"undercut_{h}d"] for x in cases]),
                   "retest_or_undercut": share([x[f"retest_{h}d"] for x in cases])} for h in WINDOWS}
    u = sh[str(PRIMARY)]["undercut"]
    r = sh[str(PRIMARY)]["retest_or_undercut"]
    if not cases:
        summary = f"Today's bounce is {x_today*100:.1f}% off the low; no past 10-20% correction matched."
    elif u["share"] is None:
        summary = (f"Today's bounce is {x_today*100:.1f}% off the current low; only {u['n']} past 10-20% corrections bounced that much "
                   f"(too few cases to give shares).")
    else:
        summary = (f"Today's bounce is {x_today*100:.1f}% off the current low; after {len(cases)} past 10-20% corrections bounced that much, "
                   f"the low was undercut within {PRIMARY} trading days {u['share']:.0%} of the time and retested or undercut "
                   f"{r['share']:.0%}; the lowest close in the next {PRIMARY} days sat a median {by_h[str(PRIMARY)]['median']:+.1f}% from the low (negative = undercut).")
    method = ("The 'low' is the lowest close since the last record close. Past cases come from the same record-high episodes: on each date the "
              "depth of the lowest close so far must be between 10% and 20% (judged on that date, not with hindsight, so corrections that later "
              "became bear markets are not filtered out), and the close must be at least X% above that running low, where X is today's bounce "
              "(floored at 1%). The first such date per episode is the case. Over the next 10/21/63 trading days the lowest close is compared "
              "with the low: negative = undercut, a close within 1% above the low counts as a retest. 'Hit' here means the low held.")
    return block(ID, TITLE, today, summary, stats, cases, method, ["S&P 500 daily close (price index)"],
                 stats_by_horizon=by_h, extra={"shares_by_window": sh})
