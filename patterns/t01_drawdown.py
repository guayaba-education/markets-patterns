"""T1 Drawdown analogs."""
import numpy as np

from engine.common import block, clean, dd_arrays, fmt_stats, fwd_pct, iso, make_stats, share

ID = "T1"
TITLE = "Drawdown analogs: past declines that reached today's deepest drawdown"
NEEDS = ["sp500"]
HORIZONS = [5, 21, 63, 126, 252]
PRIMARY = 63
LOWER_BY = 1.0  # "went lower" = a later close at least 1% below the close on the case date


def compute(D, depth=None):
    """depth: override the current episode's deepest drawdown in percent (used by the look-ahead test)."""
    s = D["sp500"]
    c, peak, dd, starts, ends = dd_arrays(s)
    N = len(c)
    rec = starts[-1]
    seg_now = dd[rec:] * 100.0
    low_off = int(np.argmin(seg_now))
    max_dd = float(seg_now[low_off]) if depth is None else float(depth)  # deepest point of today's episode so far (percent, <= 0)
    today_dd = dd[-1] * 100.0
    today = {
        "asof": iso(s.index[-1]), "close": clean(c[-1]), "record_close": clean(c[rec]),
        "record_date": iso(s.index[rec]), "drawdown_pct": clean(today_dd),
        "max_drawdown_current_episode_pct": clean(max_dd), "max_drawdown_date": iso(s.index[rec + low_off]) if depth is None else None,
        "lowest_close_current_episode": clean(c[rec:].min()),
        "trading_days_since_high": int(N - 1 - rec), "in_10pct_correction": bool(today_dd <= -10.0),
        "analog_depth_pct": clean(min(max_dd, -10.0) if max_dd > -10.0 else max_dd),
    }
    shallow = max_dd > -10.0
    if shallow:
        today["note"] = ("Today's episode has not yet reached a 10% decline, so analogs are past episodes that LATER became 10%+ declines "
                         "(selected with hindsight): downside in these cases is overstated.")
    need = min(max_dd, -10.0)  # an analog must have reached today's deepest drawdown, and at least 10%
    cases, episodes = [], 0
    for a, b in zip(starts[:-1], ends[:-1]):  # the last group is today's own, still open
        seg = dd[a:b] * 100.0
        if seg.min() > -10.0:
            continue
        episodes += 1
        hits = np.flatnonzero(seg <= need)
        if hits.size == 0:
            continue
        m = a + hits[0]  # first date this episode reached that depth: only data up to here is used to pick it
        low_idx = a + int(np.argmin(c[a:b]))
        after = c[m + 1:b]
        case = {
            "date": iso(s.index[m]), "peak_date": iso(s.index[a]),
            "drawdown_at_match_pct": clean(dd[m] * 100), "trading_days_since_peak": int(m - a),
            "episode_max_drawdown_pct": clean(seg.min()), "episode_low_date": iso(s.index[low_idx]),
            "went_lower_1pct": bool(after.size and after.min() <= c[m] * (1 - LOWER_BY / 100)),
            "became_20pct_bear": bool(seg.min() <= -20.0),
        }
        for h in HORIZONS:
            case[f"fwd_{h}d"] = fwd_pct(c, m, h)
        cases.append(case)
    dates = [x["date"] for x in cases]
    by_h = {str(h): make_stats([x[f"fwd_{h}d"] for x in cases], dates) for h in HORIZONS}
    stats = dict(by_h[str(PRIMARY)], horizon_days=PRIMARY)
    ll = share([x["went_lower_1pct"] for x in cases])
    bear = share([x["became_20pct_bear"] for x in cases])
    lead = (f"The S&P is {abs(today_dd):.1f}% below its record close; this decline already reached {abs(max_dd):.1f}% "
            f"({today['trading_days_since_high']} trading days since the high)")
    if not cases:
        summary = lead + "; no past decline reached that depth."
    else:
        parts = [f"{lead}. From the date {len(cases)} past declines first reached {abs(need):.1f}%, the {PRIMARY}-day forward return was "
                 f"{fmt_stats(by_h[str(PRIMARY)])}"]
        if ll["share"] is not None:
            parts.append(f"{ll['share']:.0%} later closed at least 1% below that day's close and {bear['share']:.0%} became 20%+ bear markets")
        else:
            parts.append("the later-low and bear-market shares need at least 5 cases")
        summary = "; ".join(parts) + "."
    method = ("Record closes split the price history into episodes (a new episode starts at each record close). Today's episode has a deepest "
              f"drawdown so far ({abs(max_dd):.1f}%), which is kept even after a bounce. Analogs are past episodes whose drawdown from their own "
              "record reached at least that depth (and at least 10%). The case date is the first close on which that episode's drawdown reached "
              "that depth, so it is chosen with data up to that date only, and forward 5/21/63/126/252-day price returns start from that close. "
              "'Lower low' (went_lower_1pct) = after the case date and before the episode recovered its record, at least one close was 1% or more "
              "below the case-date close. 'Bear' = the episode's maximum decline reached 20% or more. Both flags describe the outcome and are not "
              "known on the case date. Matching on the deepest point rather than on today's partial rebound avoids comparing a bounce with "
              "episodes that merely dipped to that level on the way down. Today's own episode is excluded."
              + (" HINDSIGHT FLAG: because today's episode is shallower than 10%, analogs are those that later reached 10%." if shallow else ""))
    return block(ID, TITLE, today, summary, stats, cases, method,
                 ["S&P 500 daily close (price index): Yahoo Finance ^GSPC, FRED SP500 fallback, cached in data/cache/sp500.csv"],
                 stats_by_horizon=by_h, extra={"episodes_10pct_since_1950": episodes, "went_lower_1pct_share": ll, "bear_20pct_share": bear},
                 hindsight_note="'went_lower_1pct' and 'became_20pct_bear' describe what happened after each case date; they are not known on it.")
