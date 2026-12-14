"""T1 Drawdown analogs."""
import numpy as np

from engine import config
from engine.common import block, clean, dd_arrays, fmt_stats, fwd_pct, iso, make_stats, rank_among, share

ID = "T1"
TITLE = "Drawdown analogs: past declines that reached today's depth and then held their low"
NEEDS = ["sp500"]
HORIZONS = [5, 21, 63, 126, 252]
PRIMARY = 63
LOWER_BY = 1.0  # "went lower" = a later close at least 1% below the reference close


def _forwards(c, i):
    return {f"fwd_{h}d": fwd_pct(c, i, h) for h in HORIZONS}


def compute(D, depth=None, days=None, band=None):
    """depth / days override today's deepest drawdown (percent) and days since the low (used by the look-ahead test);
    band overrides config.T1_DEPTH_BAND_POINTS."""
    band = config.T1_DEPTH_BAND_POINTS if band is None else float(band)
    s = D["sp500"]
    c, peak, dd, starts, ends = dd_arrays(s)
    N = len(c)
    rec = starts[-1]
    seg_now = dd[rec:] * 100.0
    low_i = rec + int(np.argmin(seg_now))                       # lowest close of today's episode so far
    max_dd = float(seg_now[low_i - rec]) if depth is None else float(depth)
    n_hold = int(N - 1 - low_i) if days is None else int(days)  # trading days since that low with no lower close
    today_dd = dd[-1] * 100.0
    bounce = (c[-1] / c[low_i] - 1.0) * 100.0
    shallow = max_dd > -10.0
    need = min(max_dd, -10.0)
    lo_depth = max(abs(max_dd) - band, config.T1_MIN_DEPTH_PCT)   # held low must be between lo_depth and hi_depth (percent below record)
    hi_depth = abs(max_dd) + band
    today = {
        "asof": iso(s.index[-1]), "close": clean(c[-1]), "record_close": clean(c[rec]), "record_date": iso(s.index[rec]),
        "drawdown_pct": clean(today_dd), "max_drawdown_current_episode_pct": clean(max_dd),
        "low_date": iso(s.index[low_i]), "low_close": clean(c[low_i]),
        "trading_days_since_low_without_lower_close": n_hold, "bounce_from_low_pct": clean(bounce),
        "trading_days_since_high": int(N - 1 - rec), "in_10pct_correction": bool(today_dd <= -10.0),
        "analog_depth_band_pct": [clean(lo_depth), clean(hi_depth)],
    }
    if shallow:
        today["note"] = ("Today's episode has not yet reached a 10% decline, so analogs are past episodes that LATER became 10%+ declines "
                         "(selected with hindsight): downside in these cases is overstated.")
    unbanded, early, episodes = [], [], 0
    for a, b in zip(starts[:-1], ends[:-1]):  # the last group is today's own, still open
        seg = c[a:b]
        ddp = dd[a:b] * 100.0
        if ddp.min() > -10.0:
            continue
        episodes += 1
        ep_min = ddp.min()
        # secondary: first close at which the episode reached the depth (before any bounce is known)
        hits = np.flatnonzero(ddp <= need)
        if hits.size:
            m = a + hits[0]
            after = c[m + 1:b]
            early.append({"date": iso(s.index[m]), "peak_date": iso(s.index[a]), "drawdown_at_match_pct": clean(dd[m] * 100),
                          "episode_max_drawdown_pct": clean(ep_min),
                          "went_lower_1pct": bool(after.size and after.min() <= c[m] * (1 - LOWER_BY / 100)),
                          "became_20pct_bear": bool(ep_min <= -20.0), **_forwards(c, m)})
        # Held low: the first low, after the episode reached today's depth, that is followed by n_hold trading days with no lower close.
        # The case date is the first day this is true, so only data up to that date is used.
        run_min_i = a
        for t in range(a, b):
            if c[t] < c[run_min_i]:
                run_min_i = t
            if dd[run_min_i] * 100.0 <= need and t - run_min_i >= n_hold:
                after = c[t + 1:b]
                low_c = c[run_min_i]
                depth_low = -dd[run_min_i] * 100.0
                case = {
                    "date": iso(s.index[t]), "peak_date": iso(s.index[a]), "low_date": iso(s.index[run_min_i]), "low_close": clean(low_c),
                    "low_depth_pct": clean(-depth_low), "in_depth_band": bool(lo_depth <= depth_low <= hi_depth),
                    "trading_days_since_low": int(t - run_min_i),
                    "bounce_from_low_pct": clean((c[t] / low_c - 1) * 100), "episode_max_drawdown_pct": clean(ep_min),
                    "later_closed_1pct_below_low": bool(after.size and after.min() <= low_c * (1 - LOWER_BY / 100)),
                    "became_20pct_after_low": bool(depth_low < 20.0 and after.size and after.min() <= c[a] * 0.8),  # 20% crossed after the held low
                    "became_20pct_bear": bool(ep_min <= -20.0),                                   # episode-level (may already be past 20% at the held low)
                    **_forwards(c, t)}
                unbanded.append(case)
                break
    cases = [x for x in unbanded if x["in_depth_band"]]
    def pack(cs):
        d = [x["date"] for x in cs]
        by = {str(h): make_stats([x[f"fwd_{h}d"] for x in cs], d) for h in HORIZONS}
        return by, share([x["later_closed_1pct_below_low"] for x in cs]), share([x["became_20pct_after_low"] for x in cs])

    by_h, ll, bear = pack(cases)
    by_u, ll_u, bear_u = pack(unbanded)
    bear_u_ep = share([x["became_20pct_bear"] for x in unbanded])
    stats = dict(by_h[str(PRIMARY)], horizon_days=PRIMARY)
    rank = rank_among(bounce, [x["bounce_from_low_pct"] for x in cases],
                      f"bounce from the low, today vs banded analogs {n_hold} trading days after their low")
    today["bounce_rank_vs_analogs"] = rank
    e_dates = [x["date"] for x in early]
    e_by_h = {str(h): make_stats([x[f"fwd_{h}d"] for x in early], e_dates) for h in HORIZONS}
    e_ll = share([x["went_lower_1pct"] for x in early])
    e_bear = share([x["became_20pct_bear"] for x in early])

    def pc(sh):
        return f"{sh['share']:.0%}" if sh["share"] is not None else f"n/a ({sh['label']})"

    secondary_line = (f"Before the bounce is known (from the first close each of {len(early)} past declines reached {abs(need):.1f}%): "
                      f"{PRIMARY}-day {fmt_stats(e_by_h[str(PRIMARY)])}" if early else "Before the bounce is known: no past decline reached that depth")
    if e_ll["share"] is not None:
        secondary_line += f"; {e_ll['share']:.0%} later closed 1%+ below that day's close; {e_bear['share']:.0%} became 20%+ bears"
    unbanded_line = (f"Includes deeper first lows ({len(unbanded)} analogs, deepest held low {abs(min((x['low_depth_pct'] for x in unbanded), default=0)):.0f}% "
                     f"below the record): {PRIMARY}-day {fmt_stats(by_u[str(PRIMARY)])}; {pc(ll_u)} later closed 1%+ below their low; "
                     f"{pc(bear_u)} had a 20%+ decline after the held low ({pc(bear_u_ep)} of the episodes reached 20%+, some already past it when matched)")
    band_txt = f"{lo_depth:.1f}% to {hi_depth:.1f}%"
    lead = (f"The S&P is {abs(today_dd):.1f}% below its record close. This decline reached {abs(max_dd):.1f}% (low {today['low_date']}), "
            f"and the low has held for {n_hold} trading days with a {bounce:.1f}% bounce")
    if not cases:
        primary_line = lead + f"; no past decline had a first held low between {band_txt} deep."
    else:
        bits = [f"{lead}. After {len(cases)} past declines whose first held low (held {n_hold} days) was {band_txt} deep, the {PRIMARY}-day "
                f"forward return from that day was {fmt_stats(by_h[str(PRIMARY)])}"]
        bits.append(f"{pc(ll)} later closed 1%+ below the held low and {pc(bear)} went on to a 20%+ decline after it")
        if rank:
            bits.append(f"today's bounce is {rank['text']}")
        primary_line = "; ".join(bits) + "."
    summary = primary_line + " " + unbanded_line + ". " + secondary_line + "."
    method = ("Record closes split the price history into episodes (a new episode starts at each record close). Today's episode has a lowest "
              f"close so far ({abs(max_dd):.1f}% below the record) and has gone {n_hold} trading days since it without a lower close. "
              "DEFINITION of an analog's HELD LOW: the first low, after that episode had reached today's max depth (and at least 10%), that is "
              f"followed by {n_hold} trading days with no lower close. The case date is the day the {n_hold} days are complete, so it is chosen "
              "with data up to that date only, and forward 5/21/63/126/252-day price returns start from that close. Every decline eventually has "
              "a bottom that holds, so the first held low can be far deeper than today's (some are already bear markets when they match); "
              f"therefore the PRIMARY set is BANDED: the held low's depth must be within today's max depth +/- {band:g} points "
              f"({band_txt}, and at least 10%; setting T1_DEPTH_BAND_POINTS in engine/config.py). 'Later closed 1% below the held low' = after "
              "the case date and before the episode regained its record, a close 1% or more under that low. 'Went on to a 20%+ decline' counts "
              "only a 20% fall from the record that happens after the case date (so after the held low); the episode-level share, which includes "
              "episodes already past 20% when matched, is shown only in the unbanded set. Both flags describe the outcome and are not known on "
              "the case date. The bounce rank compares today's bounce off the low with each banded analog's bounce on its case date. The 'unbanded' "
              "set ('includes deeper first lows') applies no depth band. The 'secondary' set ('before the bounce is known') uses the first close "
              "at which each past episode reached the same depth, with no holding condition. Today's own episode is excluded."
              + (" HINDSIGHT FLAG: because today's episode is shallower than 10%, analogs are those that later reached 10%." if shallow else ""))
    return block(ID, TITLE, today, summary, stats, cases, method,
                 ["S&P 500 daily close (price index), cached in data/cache/sp500.csv"],
                 stats_by_horizon=by_h,
                 unbanded={"label": "includes deeper first lows (no depth band)", "cases": unbanded, "stats_by_horizon": by_u,
                           "stats": dict(by_u[str(PRIMARY)], horizon_days=PRIMARY), "later_closed_1pct_below_low_share": ll_u,
                           "went_on_to_20pct_after_low_share": bear_u, "episode_reached_20pct_share": bear_u_ep,
                           "summary": unbanded_line + "."},
                 secondary={"label": "before the bounce is known (first close at the same depth, no holding condition)", "cases": early,
                            "stats_by_horizon": e_by_h, "stats": dict(e_by_h[str(PRIMARY)], horizon_days=PRIMARY),
                            "went_lower_1pct_share": e_ll, "bear_20pct_share": e_bear, "summary": secondary_line + "."},
                 extra={"episodes_10pct_since_1950": episodes, "later_closed_1pct_below_low_share": ll, "went_on_to_20pct_after_low_share": bear},
                 hindsight_note="'later_closed_1pct_below_low' and 'became_20pct_after_low' describe what happened after each case date; they are not known on it.")
