"""T1 Drawdown analogs."""
import numpy as np

from engine.common import block, clean, dd_arrays, fmt_stats, fwd_pct, iso, make_stats, share

ID = "T1"
TITLE = "Drawdown analogs: past 10%+ declines at today's depth"
NEEDS = ["sp500"]
HORIZONS = [5, 21, 63, 126, 252]
PRIMARY = 63


def compute(D, depth=None):
    """depth: override today's drawdown in percent (used by the look-ahead test)."""
    s = D["sp500"]
    c, peak, dd, starts, ends = dd_arrays(s)
    N = len(c)
    today_dd = dd[-1] * 100.0 if depth is None else float(depth)
    rec = starts[-1]
    today = {
        "asof": iso(s.index[-1]), "close": clean(c[-1]), "record_close": clean(c[rec]),
        "record_date": iso(s.index[rec]), "drawdown_pct": clean(today_dd),
        "trading_days_since_high": int(N - 1 - rec), "in_10pct_correction": bool(today_dd <= -10.0),
    }
    if today_dd > -9.0:
        today["note"] = ("Today's decline is shallower than 10%, so past episodes are those that LATER became "
                         "10%+ declines (selected with hindsight): downside in these cases is overstated.")
    cases, episodes = [], 0
    for a, b in zip(starts[:-1], ends[:-1]):  # the last group is today's own, still open
        seg = dd[a:b] * 100.0
        if seg.min() > -10.0:
            continue
        episodes += 1
        hits = np.flatnonzero(np.abs(seg - today_dd) <= 1.0)
        if hits.size == 0:
            continue
        m = a + hits[0]
        low_idx = a + int(np.argmin(c[a:b]))
        low_before = c[a:m + 1].min()
        after = c[m + 1:b]
        case = {
            "date": iso(s.index[m]), "peak_date": iso(s.index[a]),
            "drawdown_at_match_pct": clean(dd[m] * 100), "trading_days_since_peak": int(m - a),
            "episode_max_drawdown_pct": clean(seg.min()), "episode_low_date": iso(s.index[low_idx]),
            "lower_low_after": bool(after.size and after.min() < low_before),
            "became_20pct_bear": bool(seg.min() <= -20.0),
        }
        for h in HORIZONS:
            case[f"fwd_{h}d"] = fwd_pct(c, m, h)
        cases.append(case)
    dates = [x["date"] for x in cases]
    by_h = {str(h): make_stats([x[f"fwd_{h}d"] for x in cases], dates) for h in HORIZONS}
    stats = dict(by_h[str(PRIMARY)], horizon_days=PRIMARY)
    ll = share([x["lower_low_after"] for x in cases])
    bear = share([x["became_20pct_bear"] for x in cases])
    if not cases:
        summary = (f"The S&P is {abs(today_dd):.1f}% below its record close; no past 10%+ decline matched that depth.")
    else:
        parts = [f"The S&P is {abs(today_dd):.1f}% below its record close ({today['trading_days_since_high']} trading days since the high); "
                 f"after {len(cases)} past 10%+ declines reached that depth, the {PRIMARY}-day forward return was {fmt_stats(by_h[str(PRIMARY)])}"]
        if ll["share"] is not None:
            parts.append(f"{ll['share']:.0%} went on to a lower low and {bear['share']:.0%} became 20%+ bear markets")
        else:
            parts.append("lower-low and bear-market shares need at least 5 cases")
        summary = "; ".join(parts) + "."
    method = ("Record closes split the price history into episodes (a new episode starts at each record close). Every episode that "
              "fell 10% or more from its closing high is an analog. For each, the first date its drawdown from that high was within "
              "1 percentage point of today's drawdown is the case date; only data up to that date is used to pick it. Forward returns are "
              "price returns over 5/21/63/126/252 trading days from that close. 'Lower low' = the index later closed below the lowest close "
              "reached up to the case date, before the episode recovered its high; 'bear' = the episode's maximum decline reached 20% or more. "
              "Those two flags describe the outcome and are not known on the case date. Today's own episode is excluded.")
    return block(ID, TITLE, today, summary, stats, cases, method,
                 ["S&P 500 daily close (price index), Stooq/Yahoo Finance/FRED SP500, cached in data/cache/sp500.csv"],
                 stats_by_horizon=by_h, extra={"episodes_10pct_since_1950": episodes, "lower_low_share": ll, "bear_20pct_share": bear})
