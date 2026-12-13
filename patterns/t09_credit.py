"""T9 Credit."""
import numpy as np

from engine.common import block, clean, episode_starts, fmt_stats, fwd_pct, iso, make_stats, pct_rank

ID = "T9"
TITLE = "Credit: high-yield spread level and 63-day widening"
NEEDS = ["sp500", "BAMLH0A0HYM2", "BAA10Y"]
HORIZONS = [21, 63, 126, 252]
PRIMARY = 63
WIN = 63


def _cases(s, x, thr, label):
    c = s.to_numpy(float)
    ch = x - x.shift(WIN)
    sig = list(ch[ch >= thr].index)
    out = []
    for d in episode_starts(sig, 90):
        i = int(s.index.searchsorted(d))
        if i >= len(c):
            continue
        case = {"date": iso(d), "series": label, "spread": clean(x[d]), "widening_63d_pp": clean(ch[d]), "sp500_date": iso(s.index[i])}
        for h in HORIZONS:
            case[f"fwd_{h}d"] = fwd_pct(c, i, h)
        out.append(case)
    return out, ch


def compute(D):
    s = D["sp500"]
    hy = D["BAMLH0A0HYM2"].dropna()
    baa = D["BAA10Y"].dropna()
    hy_cases, hy_ch = _cases(s, hy, 1.5, "BAMLH0A0HYM2")
    baa_cases, baa_ch = _cases(s, baa, 1.0, "BAA10Y")
    by_h = {}
    for lab, cs in (("hy_150bp", hy_cases), ("baa10y_100bp_proxy", baa_cases)):
        for h in HORIZONS:
            by_h[f"{lab}_{h}d"] = make_stats([x[f"fwd_{h}d"] for x in cs], [x["date"] for x in cs])
    stats = dict(by_h[f"hy_150bp_{PRIMARY}d"], horizon_days=PRIMARY)
    today = {
        "hy_oas": {"asof": iso(hy.index[-1]), "value": clean(hy.iloc[-1]), "percentile_in_available_history": pct_rank(hy.to_numpy(), hy.iloc[-1]),
                   "history_starts": iso(hy.index[0]), "change_63d_pp": clean(hy_ch.iloc[-1]),
                   "history_note": "The requested percentile since 1997 is not possible: FRED serves about 3 years of this ICE BofA series. "
                                   "The cache keeps what has been downloaded, so the history grows from the first run."},
        "baa10y_proxy": {"asof": iso(baa.index[-1]), "value": clean(baa.iloc[-1]), "percentile_since_1986": pct_rank(baa.to_numpy(), baa.iloc[-1]),
                         "history_starts": iso(baa.index[0]), "change_63d_pp": clean(baa_ch.iloc[-1])},
    }
    pb = by_h[f"baa10y_100bp_proxy_{PRIMARY}d"]
    summary = (f"High-yield spread is {hy.iloc[-1]:.2f} pp ({today['hy_oas']['percentile_in_available_history']:.0f}th percentile since "
               f"{hy.index[0]:%b %Y}, only ~3 years available), {hy_ch.iloc[-1]:+.2f} pp over 63 days; after {len(hy_cases)} widening(s) of 150bp+ the S&P's "
               f"{PRIMARY}-day return was {fmt_stats(by_h[f'hy_150bp_{PRIMARY}d'])}. Long-history proxy (Baa-10y, 100bp+ widenings since 1986): "
               f"{fmt_stats(pb)}.")
    method = ("Spread = ICE BofA US High Yield OAS (BAMLH0A0HYM2), in percentage points. A case is a day when the spread is 150bp (1.5 pp) or more above its "
              "value 63 observations earlier; cases within 90 days of each other count once (first date). FRED now serves only about three years of "
              "this series, so the sample is tiny and the percentile covers only the downloaded history. As a long-history cross-check the same test "
              "runs on Moody's Baa yield minus the 10-year Treasury (BAA10Y, since 1986) with a 100bp threshold, because that series moves less than "
              "high-yield spreads; its cases are listed too (field 'series'). Forward S&P price returns start at the first close on or after the case date.")
    return block(ID, TITLE, today, summary, stats, hy_cases + baa_cases, method,
                 ["FRED BAMLH0A0HYM2, BAA10Y", "S&P 500 daily close (price index)"], stats_by_horizon=by_h)
