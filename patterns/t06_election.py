"""T6 Midterm election cycle."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from engine.common import block, clean, fmt_stats, fwd_pct, iso, make_stats, pct_rank, rank_among

ID = "T6"
TITLE = "Midterm election cycle: the year after the last close before the election"
NEEDS = ["sp500"]


def election_day(y: int) -> date:
    """US general election: Tuesday after the first Monday of November."""
    first = date(y, 11, 1)
    monday = first + timedelta(days=(7 - first.weekday()) % 7)
    return monday + timedelta(days=1)


def compute(D, elapsed=None):
    s = D["sp500"]
    idx = s.index
    c = s.to_numpy(float)
    N = len(c)
    asof = idx[-1]
    cur_year = asof.year if asof.year % 4 == 2 else None
    # current cycle (the most recent midterm year that has reached its election)
    cur = None
    for y in range(asof.year, asof.year - 4, -1):
        if y % 4 == 2:
            e = pd.Timestamp(election_day(y))
            i = int(idx.searchsorted(e, side="left")) - 1  # last close strictly before election day
            if i >= 0 and idx[i] < e <= asof + pd.Timedelta(days=366):
                cur = (y, i, e)
            break
    el = elapsed
    if el is None and cur is not None and idx[cur[1]] < asof and cur[2] <= asof:
        el = N - 1 - cur[1]
    cases = []
    for y in range(1950, asof.year + 1, 4):
        if y % 4 != 2 or (cur is not None and y == cur[0]):
            continue
        e = pd.Timestamp(election_day(y))
        i = int(idx.searchsorted(e, side="left")) - 1
        if i < 0 or idx[i].year != y:
            continue
        yr = np.flatnonzero(idx.year == y)
        lo = int(yr[np.argmin(c[yr])])
        cases.append({"date": iso(idx[i]), "election_day": iso(e), "midterm_year": y, "close": clean(c[i]),
                      "fwd_252d": fwd_pct(c, i, 252),
                      "fwd_same_elapsed_days": fwd_pct(c, i, el) if el else None,
                      "midterm_year_low_date": iso(idx[lo]), "fwd_252d_from_midterm_year_low": fwd_pct(c, lo, 252),
                      "low_is_hindsight": True})
    d = [x["date"] for x in cases]
    s252 = make_stats([x["fwd_252d"] for x in cases], d)
    slow = make_stats([x["fwd_252d_from_midterm_year_low"] for x in cases], [x["midterm_year_low_date"] for x in cases])
    sel = make_stats([x["fwd_same_elapsed_days"] for x in cases], d)
    today = {"asof": iso(asof), "cycle_start": None}
    ret = None
    if cur is not None:
        y, i, e = cur
        ret = clean((c[-1] / c[i] - 1) * 100) if idx[i] < asof else None
        yr = np.flatnonzero(idx.year == y)
        lo = int(yr[np.argmin(c[yr])])
        hist = [x["fwd_same_elapsed_days"] for x in cases if x["fwd_same_elapsed_days"] is not None]
        today.update({"cycle_start": iso(idx[i]), "election_day": iso(e), "start_close": clean(c[i]),
                      "trading_days_elapsed": int(N - 1 - i), "return_since_start_pct": ret,
                      "percentile_vs_past_same_elapsed": pct_rank(hist, ret) if ret is not None and hist else None,
                      "rank_vs_past_midterms": rank_among(ret, hist, f"return since the pre-election close, after {N - 1 - i} trading days"),
                      "closest_cases": [{"midterm_year": x["midterm_year"], "date": x["date"], "same_elapsed_return_pct": x["fwd_same_elapsed_days"],
                                         "fwd_252d": x["fwd_252d"]}
                                        for x in sorted((x for x in cases if x["fwd_same_elapsed_days"] is not None),
                                                        key=lambda x: abs(x["fwd_same_elapsed_days"] - ret))[:3]],
                      "midterm_year_low_to_date": iso(idx[lo]), "return_from_year_low_pct": clean((c[-1] / c[lo] - 1) * 100)})
    if ret is None:
        summary = (f"The {cur_year or 'current'} midterm election has not yet happened or has no closes after it; "
                   f"past midterms returned {fmt_stats(s252)} over the 252 trading days after the last pre-election close.")
    else:
        rk = today["rank_vs_past_midterms"]
        cl = "; ".join(f"{x['midterm_year']}: {x['same_elapsed_return_pct']:+.1f}% then {x['fwd_252d']:+.1f}% over 252 days"
                       if x["fwd_252d"] is not None else f"{x['midterm_year']}: {x['same_elapsed_return_pct']:+.1f}%"
                       for x in today["closest_cases"])
        summary = (f"Since the {today['cycle_start']} close the S&P is {ret:+.1f}% after {today['trading_days_elapsed']} trading days: "
                   f"{rk['text'] if rk else 'no rank'} among midterms at the same point (median {sel['median']:+.1f}%, n={sel['n']}). "
                   f"Closest past cases: {cl}. The full 252 days after the pre-election close returned {fmt_stats(s252)}.")
    method = ("Start = the last S&P close before each midterm election day (Tuesday after the first Monday in November; 1950-2022). "
              "Forward 252-trading-day price return from that close; also the return over the same number of trading days that the current "
              "cycle has run. HINDSIGHT FLAG: midterm-year low = the lowest close of that calendar year, found with hindsight (it is only known at year-end, "
              "so that column is flagged low_is_hindsight and cannot be traded in real time). The current cycle starts at the last close before "
              "the most recent election day.")
    return block(ID, TITLE, today, summary, s252, cases, method, ["S&P 500 daily close (price index)", "US election calendar rule"],
                 hindsight_note="midterm-year lows (and the returns measured from them) are only known at year end; they cannot be identified in real time.",
                 stats_by_horizon={"252d_from_election_eve": s252, "252d_from_midterm_year_low_hindsight": slow,
                                   "same_elapsed_days_as_current_cycle": sel})
