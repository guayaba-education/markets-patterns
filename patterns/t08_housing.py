"""T8 Housing turns."""
import numpy as np
import pandas as pd

from engine.common import block, clean, fmt_stats, fwd_pct, iso, make_stats, max_drawdown_pct, pct_rank, asof_value

ID = "T8"
TITLE = "Housing turns: real Case-Shiller falling year on year for 6+ months"
NEEDS = ["sp500", "CSUSHPINSA", "CPIAUCSL", "MORTGAGE30US"]
H12, H24 = 252, 504
RELEASE_LAG_MONTHS = 3  # Case-Shiller for month M is published at the end of M+2


def compute(D):
    s = D["sp500"]
    c = s.to_numpy(float)
    cs, cpi = D["CSUSHPINSA"].dropna(), D["CPIAUCSL"].dropna()
    df = pd.concat([cs, cpi], axis=1, join="inner")
    df.columns = ["cs", "cpi"]
    real = df["cs"] / df["cpi"]
    yoy = (real / real.shift(12) - 1) * 100
    neg = (yoy < 0).to_numpy()
    yoy = yoy.dropna()
    months = yoy.index
    negs = (yoy < 0).to_numpy()
    cases = []
    k = 0
    cur_streak = 0
    while k < len(negs):
        if not negs[k]:
            k += 1
            continue
        j = k
        while j < len(negs) and negs[j]:
            j += 1
        run = j - k
        if run >= 6:
            conf = months[k + 5]  # month in which the 6th straight negative reading occurred
            avail = conf + pd.DateOffset(months=RELEASE_LAG_MONTHS)
            i = int(s.index.searchsorted(avail))
            case = {"date": iso(avail), "streak_start_month": iso(months[k]), "sixth_negative_month": iso(conf),
                    "streak_length_months": int(run), "ongoing": bool(j == len(negs)),
                    "real_yoy_at_confirmation_pct": clean(yoy.iloc[k + 5])}
            if i < len(c):
                case["sp500_date"] = iso(s.index[i])
                case["fwd_12m"] = fwd_pct(c, i, H12)
                case["fwd_24m"] = fwd_pct(c, i, H24)
                case["max_drawdown_12m"] = max_drawdown_pct(c[i:i + H12 + 1]) if i + H12 < len(c) else None
                case["max_drawdown_24m"] = max_drawdown_pct(c[i:i + H24 + 1]) if i + H24 < len(c) else None
            else:
                case.update(sp500_date=None, fwd_12m=None, fwd_24m=None, max_drawdown_12m=None, max_drawdown_24m=None)
            cases.append(case)
        if j == len(negs):
            cur_streak = run
        k = j
    dates = [x["date"] for x in cases]
    s12 = make_stats([x["fwd_12m"] for x in cases], dates)
    s24 = make_stats([x["fwd_24m"] for x in cases], dates)
    m12 = make_stats([x["max_drawdown_12m"] for x in cases], dates, hit=False)
    m24 = make_stats([x["max_drawdown_24m"] for x in cases], dates, hit=False)
    mort = D["MORTGAGE30US"].dropna()
    prev = mort.index.searchsorted(mort.index - pd.Timedelta(days=365), side="right") - 1
    ok = (mort.index - pd.Timedelta(days=365)) >= mort.index[0]
    chg = pd.Series(np.where(ok, mort.to_numpy() - mort.to_numpy()[np.maximum(prev, 0)], np.nan), index=mort.index).dropna()
    mortgage = {"asof": iso(mort.index[-1]), "rate": clean(mort.iloc[-1]), "change_12m_pp": clean(chg.iloc[-1]),
                "level_percentile_since_1971": pct_rank(mort.to_numpy(), mort.iloc[-1]),
                "change_12m_percentile_since_1971": pct_rank(chg.to_numpy(), chg.iloc[-1]), "history_starts": iso(mort.index[0])}
    today = {"case_shiller_latest_month": iso(months[-1]), "real_yoy_pct": clean(yoy.iloc[-1]),
             "current_negative_streak_months": int(cur_streak), "streak_qualifies": bool(cur_streak >= 6),
             "mortgage_30y": mortgage}
    summary = (f"Real Case-Shiller is {yoy.iloc[-1]:+.1f}% year on year (negative streak: {cur_streak} months); after {len(cases)} past 6+ month "
               f"negative streaks the S&P's 12-month forward return was {fmt_stats(s12)}. 30-year mortgage {mortgage['rate']:.2f}% "
               f"({mortgage['change_12m_pp']:+.2f} pp in 12 months, {mortgage['level_percentile_since_1971']:.0f}th percentile since 1971).")
    method = ("Real Case-Shiller = CSUSHPINSA / CPIAUCSL. Its year-on-year change is negative in a month; a case is a run of 6 or more negative months. "
              "The case date is when the sixth negative reading could first be known (month + 3 months, since the index is published at the end of "
              "the second following month), so no lookahead. Forward 12 and 24 months = 252 and 504 trading days; max drawdown is measured on closes "
              "within that window. Case-Shiller starts in 1987, so the first usable year-on-year is 1988. The mortgage block compares today's 30-year "
              "rate with 12 months ago and ranks both the level and the 12-month change against all weekly readings since 1971.")
    return block(ID, TITLE, today, summary, s12, cases, method,
                 ["FRED CSUSHPINSA, CPIAUCSL, MORTGAGE30US", "S&P 500 daily close (price index)"],
                 stats_by_horizon={"fwd_12m": s12, "fwd_24m": s24, "max_drawdown_12m": m12, "max_drawdown_24m": m24})
