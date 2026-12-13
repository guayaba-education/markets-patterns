"""T11 Major-low spacing."""
import numpy as np

from engine.common import block, clean, dd_arrays, iso, make_stats, months_between, share

ID = "T11"
TITLE = "Major-low spacing: lows ending declines of 15%+ (41-month cycle check)"
NEEDS = ["sp500"]
THRESH = -15.0


def lows(s):
    c, peak, dd, starts, ends = dd_arrays(s)
    out = []
    n_groups = len(starts)
    for g, (a, b) in enumerate(zip(starts, ends)):
        seg = c[a:b]
        if seg.min() / seg[0] - 1 > THRESH / 100:
            continue
        k = a + int(np.argmin(seg))
        out.append({"date": iso(s.index[k]), "close": clean(c[k]), "peak_date": iso(s.index[a]),
                    "decline_pct": clean((c[k] / c[a] - 1) * 100), "provisional": bool(g == n_groups - 1)})
    return out


def compute(D):
    s = D["sp500"]
    asof = s.index[-1]
    cases = lows(s)
    conf = [x for x in cases if not x["provisional"]]
    prev = None
    for x in cases:
        x["months_since_previous_low"] = months_between(prev, x["date"]) if prev else None
        prev = x["date"]
    gaps = [x["months_since_previous_low"] for x in cases if x["months_since_previous_low"] is not None and not x["provisional"]]
    stats = make_stats(gaps, [x["date"] for x in cases if x["months_since_previous_low"] is not None and not x["provisional"]],
                       hit=False)
    near = share([33 <= g <= 49 for g in gaps])
    latest = conf[-1]["date"] if conf else None
    since = months_between(latest, asof) if latest else None
    prov = [x for x in cases if x["provisional"]]
    today = {"asof": iso(asof), "latest_confirmed_low": latest, "months_since_latest_confirmed_low": since,
             "provisional_low_in_current_decline": prov[0] if prov else None}
    med = stats["median"]
    if med is not None:
        summary = (f"{len(conf)} lows ended 15%+ declines since 1950, a median {med:.0f} months apart (shortest {stats['worst']:.0f}, "
                   f"longest {stats['best']:.0f}); the latest, {latest}, was {since:.0f} months ago.")
    else:
        summary = "Too few major lows to measure spacing."
    method = ("Record closes split history into episodes. An episode whose lowest close was 15% or more below its starting record close contributes "
              "that lowest-close date as a major low. Months between consecutive lows use calendar days / 30.44. A low in the still-open current "
              "episode is marked provisional and is excluded from spacing. 'stats' describe the spacing in months (best = longest, worst = shortest; "
              "no hit rate). 'within_33_49_months' is the share of gaps within 41 +/- 8 months. HINDSIGHT FLAG: lows are defined with hindsight (the low is only "
              "known after the index recovers), so this is a description of history, not a signal.")
    return block(ID, TITLE, today, summary, stats, cases, method, ["S&P 500 daily close (price index)"],
                 hindsight_note="each low is only identifiable after the index recovers; this describes history and is not a signal.",
                 extra={"within_33_49_months": near, "gaps_months": gaps})
