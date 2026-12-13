"""T5 Seasonality."""
import pandas as pd

from engine.common import block, clean, fmt_stats, fwd_pct, iso, make_stats

ID = "T5"
TITLE = "Seasonality: today's calendar date, and 17 December to year end"
NEEDS = ["sp500"]
H = 10


def _on_or_before(idx, ts):
    i = int(idx.searchsorted(ts, side="right")) - 1
    return i if i >= 0 and idx[i].year == ts.year else None


def compute(D, month_day=None):
    s = D["sp500"]
    idx = s.index
    c = s.to_numpy(float)
    asof = idx[-1]
    m, d = month_day or (asof.month, asof.day)
    cases = []
    for y in range(idx[0].year, asof.year):  # completed years only
        try:
            ts = pd.Timestamp(y, m, d)
        except ValueError:
            ts = pd.Timestamp(y, m, d - 1)
        i = _on_or_before(idx, ts)
        j = _on_or_before(idx, pd.Timestamp(y, 12, 17))
        ye = int(idx.searchsorted(pd.Timestamp(y, 12, 31), side="right")) - 1
        case = {"date": iso(idx[i]) if i is not None else None, "year": y,
                f"fwd_{H}d": fwd_pct(c, i, H) if i is not None else None,
                "dec17_date": iso(idx[j]) if j is not None else None,
                "dec17_to_year_end": clean((c[ye] / c[j] - 1) * 100) if j is not None else None}
        if case["date"] or case["dec17_date"]:
            cases.append(case)
    s10 = make_stats([x[f"fwd_{H}d"] for x in cases], [x["date"] for x in cases])
    sy = make_stats([x["dec17_to_year_end"] for x in cases], [x["dec17_date"] for x in cases])
    today = {"asof": iso(asof), "calendar_date": f"{m:02d}-{d:02d}", "years_covered": f"{idx[0].year}-{asof.year - 1}",
             "dec17_window_open": bool(asof.month == 12 and asof.day >= 17)}
    summary = (f"For {asof:%b} {d}, the S&P's next-10-trading-day return across {s10['n']} years was {fmt_stats(s10)}; "
               f"17 Dec to year end was {fmt_stats(sy)}.")
    method = ("For every completed year since 1950, the start is the last close on or before today's month and day (so the start date uses only "
              "data available on it); the forward return is the price change over the next 10 trading days. The fixed window uses the last close "
              "on or before 17 December through the last close of that year. The current year is excluded until it is complete.")
    return block(ID, TITLE, today, summary, s10, cases, method, ["S&P 500 daily close (price index)"],
                 stats_by_horizon={"10d_from_today_date": s10, "dec17_to_year_end": sy})
