"""T4 Volatility regimes."""
import numpy as np

from engine.common import block, clean, fmt_stats, fwd_pct, iso, make_stats, pct_rank

ID = "T4"
TITLE = "VIX spike then calm: close above 35, then below 25 within 30 trading days"
NEEDS = ["sp500", "vix"]
HORIZONS = [5, 21, 63, 126, 252]
PRIMARY = 63


def compute(D, hi=35.0, lo=25.0, within=30):
    s = D["sp500"]
    vix = D["vix"].dropna()
    c = s.to_numpy(float)
    v = vix.to_numpy(float)
    last_hi = None
    peak = 0.0
    events = []
    for k in range(len(v)):
        if v[k] >= lo:
            if v[k] > hi:
                last_hi = k
                peak = max(peak, v[k])
        else:
            if last_hi is not None and k - last_hi <= within:
                events.append((k, last_hi, peak))
            last_hi, peak = None, 0.0
    cases = []
    for k, lh, pk in events:
        d = vix.index[k]
        i = int(s.index.searchsorted(d))
        if i >= len(c):
            continue
        case = {"date": iso(d), "sp500_date": iso(s.index[i]), "vix_close": clean(v[k]), "last_close_above_35_date": iso(vix.index[lh]),
                "trading_days_from_last_above_35": int(k - lh), "stretch_peak_vix": clean(pk)}
        for h in HORIZONS:
            case[f"fwd_{h}d"] = fwd_pct(c, i, h)
        cases.append(case)
    dates = [x["date"] for x in cases]
    by_h = {str(h): make_stats([x[f"fwd_{h}d"] for x in cases], dates) for h in HORIZONS}
    stats = dict(by_h[str(PRIMARY)], horizon_days=PRIMARY)
    pr = pct_rank(v, v[-1])
    recent = v[-(within + 1):]
    today = {"asof": iso(vix.index[-1]), "vix": clean(v[-1]), "percentile_since_1990": pr,
             "history_starts": iso(vix.index[0]), "max_vix_last_30_days": clean(recent.max()),
             "armed": bool(last_hi is not None), "data_source": D.get("_sources", {}).get("vix")}
    summary = (f"VIX closed at {v[-1]:.1f} ({pr:.0f}th percentile since {vix.index[0].year}); in {len(cases)} past spikes above 35 that "
               f"fell below 25 within 30 trading days, the S&P's {PRIMARY}-day forward return was {fmt_stats(by_h[str(PRIMARY)])}.")
    method = ("A case is the first VIX close below 25 after a stretch of closes at or above 25 that contained at least one close above 35, "
              "provided that close is no more than 30 VIX trading days after the stretch's last close above 35. Forward S&P price returns "
              "run from that day's close. Percentile = share of all VIX closes since 1990 at or below today's close. 'armed' means a "
              "close above 35 happened in the current unbroken stretch at or above 25.")
    return block(ID, TITLE, today, summary, stats, cases, method, ["Yahoo Finance ^VIX (primary), FRED VIXCLS (fallback and pre-Yahoo gaps)", "S&P 500 daily close (price index)"], stats_by_horizon=by_h)
