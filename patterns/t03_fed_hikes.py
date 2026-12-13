"""T3 Fed hikes during corrections."""
from engine.common import block, clean, dd_arrays, fmt_stats, fwd_pct, iso, make_stats

ID = "T3"
TITLE = "Fed hikes while the S&P was 10%+ below its high"
NEEDS = ["sp500", "DFEDTARU", "DFEDTAR"]
HORIZONS = [5, 21, 63, 252]
PRIMARY = 63


def compute(D):
    s = D["sp500"]
    fed = D["fedtarget"].dropna()
    c, peak, dd, starts, ends = dd_arrays(s)
    N = len(c)
    chg = fed.diff()
    hikes = chg[chg > 0]
    cases = []
    for d, up in hikes.items():
        i = int(s.index.searchsorted(d))  # first S&P close on or after the change
        if i >= N or dd[i] > -0.10:
            continue
        case = {"date": iso(d), "sp500_date": iso(s.index[i]), "target_before": clean(fed.shift(1)[d], 3),
                "target_after": clean(fed[d], 3), "drawdown_pct": clean(dd[i] * 100)}
        for h in HORIZONS:
            case[f"fwd_{h}d"] = fwd_pct(c, i, h)
        cases.append(case)
    dates = [x["date"] for x in cases]
    by_h = {str(h): make_stats([x[f"fwd_{h}d"] for x in cases], dates) for h in HORIZONS}
    stats = dict(by_h[str(PRIMARY)], horizon_days=PRIMARY)
    last_move = chg[chg != 0].dropna()
    lm = last_move.index[-1] if len(last_move) else None
    today = {"asof_fed": iso(fed.index[-1]), "fed_target_upper": clean(fed.iloc[-1], 3),
             "last_change_date": iso(lm) if lm is not None else None,
             "last_change": clean(last_move.iloc[-1], 3) if lm is not None else None,
             "sp500_drawdown_pct": clean(dd[-1] * 100), "in_10pct_correction": bool(dd[-1] <= -0.10),
             "fed_target_series_starts": iso(fed.index[0])}
    summary = (f"The S&P is {abs(dd[-1]*100):.1f}% below its record; in {len(cases)} Fed-hike days since {fed.index[0].year} that fell "
               f"during a 10%+ correction, the {PRIMARY}-day forward return was {fmt_stats(by_h[str(PRIMARY)])}.")
    method = ("The Fed target is DFEDTAR (single target, to 2008-12-15) stitched to DFEDTARU (upper bound, from 2008-12-16). A hike is any day "
              "the target is higher than the day before. A case needs the S&P close on that day (or the next close if markets were shut) "
              "to be 10% or more below its closing high. Hikes come in series, so cases are not independent. The target series starts in "
              "1982, so earlier Fed cycles are not covered.")
    return block(ID, TITLE, today, summary, stats, cases, method,
                 ["FRED DFEDTAR, DFEDTARU", "S&P 500 daily close (price index)"], stats_by_horizon=by_h)
