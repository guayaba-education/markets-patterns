"""T7 Oil shocks."""
import pandas as pd

from engine.common import block, clean, episode_starts, fmt_stats, fwd_pct, iso, make_stats, share

ID = "T7"
TITLE = "Oil shocks: +50% in 6 months"
NEEDS = ["sp500", "DCOILBRENTEU", "WTISPLC"]
HORIZONS = [63, 126, 252]
PRIMARY = 126
BRENT_START = pd.Timestamp("1987-05-20")

# US recessions, peak month -> trough month (inclusive months of contraction).
# Source: NBER Business Cycle Dating Committee, "US Business Cycle Expansions and Contractions",
# https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions
NBER_RECESSIONS = [
    ("1948-11", "1949-10"), ("1953-07", "1954-05"), ("1957-08", "1958-04"), ("1960-04", "1961-02"),
    ("1969-12", "1970-11"), ("1973-11", "1975-03"), ("1980-01", "1980-07"), ("1981-07", "1982-11"),
    ("1990-07", "1991-03"), ("2001-03", "2001-11"), ("2007-12", "2009-06"), ("2020-02", "2020-04"),
]


def recession_flags(d):
    d = pd.Timestamp(d)
    in_rec, followed = False, False
    for pk, tr in NBER_RECESSIONS:
        p = pd.Timestamp(pk + "-01")
        t = pd.Timestamp(tr + "-01") + pd.offsets.MonthEnd(0)
        if p <= d <= t:
            in_rec = True
        if d < p <= d + pd.DateOffset(months=12):
            followed = True
    return in_rec, followed


def signals(D, thr=0.5):
    """Dates when oil is up thr or more over 6 months: monthly WTI (known at month end) before Brent starts, daily Brent after."""
    out = []
    w = D["WTISPLC"].dropna()
    w = w.set_axis(w.index + pd.offsets.MonthEnd(0))  # a monthly average is only known at month end
    r = w / w.shift(6) - 1
    out += [d for d, v in r.items() if v >= thr and d < BRENT_START]
    b = D["DCOILBRENTEU"].dropna()
    prev = b.index.searchsorted(b.index - pd.DateOffset(months=6), side="right") - 1
    ok = (b.index - pd.DateOffset(months=6)) >= b.index[0]
    for k in range(len(b)):
        if ok[k] and prev[k] >= 0 and b.iloc[k] / b.iloc[prev[k]] - 1 >= thr:
            out.append(b.index[k])
    return out, b


def compute(D, thr=0.5):
    s = D["sp500"]
    c = s.to_numpy(float)
    sig, b = signals(D, thr)
    cases = []
    for d in episode_starts(sig, 180):
        i = int(s.index.searchsorted(d))
        if i >= len(c) or d < s.index[0]:
            continue
        in_rec, followed = recession_flags(d)
        case = {"date": iso(d), "sp500_date": iso(s.index[i]), "oil_source": "WTI monthly" if d < BRENT_START else "Brent daily",
                "already_in_recession": in_rec, "recession_began_within_12m": followed}
        for h in HORIZONS:
            case[f"fwd_{h}d"] = fwd_pct(c, i, h)
        cases.append(case)
    dates = [x["date"] for x in cases]
    by_h = {str(h): make_stats([x[f"fwd_{h}d"] for x in cases], dates) for h in HORIZONS}
    stats = dict(by_h[str(PRIMARY)], horizon_days=PRIMARY)
    rec = share([x["recession_began_within_12m"] for x in cases if not x["already_in_recession"]])
    p6 = b.index.searchsorted(b.index[-1] - pd.DateOffset(months=6), side="right") - 1
    chg6 = (b.iloc[-1] / b.iloc[p6] - 1) * 100
    today = {"brent_asof": iso(b.index[-1]), "brent": clean(b.iloc[-1]), "brent_6m_change_pct": clean(chg6),
             "shock_active": bool(chg6 >= thr * 100)}
    rs = f"{rec['share']:.0%}" if rec["share"] is not None else f"n/a ({rec['label']}, n={rec['n']})"
    summary = (f"Brent is {chg6:+.0f}% over 6 months; in {len(cases)} past episodes of +50% oil, the S&P's {PRIMARY}-day forward return was "
               f"{fmt_stats(by_h[str(PRIMARY)])}, and a recession began within 12 months in {rs} of cases not already in recession.")
    method = ("Oil rise of 50%+ over 6 months: WTI monthly average (FRED WTISPLC, dated at month end because the average is only known then) "
              "before Brent exists (to 1987-05-19), then daily Brent (DCOILBRENTEU) compared with its price 6 calendar months earlier. Signals within "
              "180 days of each other form one episode and the first date is the case. Forward S&P price returns from the first close on or after "
              "that date. Recession: NBER peak-to-trough months, hard-coded; 'followed' = a peak month falls within the next 12 months. "
              "S&P data starts 1950, so oil shocks before then are not tested.")
    return block(ID, TITLE, today, summary, stats, cases, method,
                 ["FRED WTISPLC, DCOILBRENTEU", "NBER business cycle dates (hard-coded in patterns/t07_oil.py)"],
                 stats_by_horizon=by_h, extra={"recession_followed_share": rec})
