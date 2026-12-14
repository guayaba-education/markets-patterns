"""Synthetic data builders for the tests."""
import numpy as np
import pandas as pd

# (date, level) waypoints; all dates are business days. Straight lines between them.
PLANTED = [
    ("2000-01-03", 100), ("2000-12-29", 200),   # up
    ("2001-06-29", 158),                        # A: -21.0% from 200 (bear, 20%+)  -> low 2001-06-29
    ("2002-06-28", 220),                        # new record
    ("2003-01-31", 180),                        # B: -18.2% from 220               -> low 2003-01-31
    ("2004-01-30", 262),                        # new record
    ("2004-06-30", 229.0),                      # C: -12.6% from 262
    ("2004-07-30", 245), ("2004-08-31", 224),   # C retest: undercuts the 229.0 low by 2.2%
    ("2005-06-30", 300),                        # new record
    ("2005-07-14", 258),                        # F: -14.0% crash in 10 days ...
    ("2005-07-28", 305),                        # ... new record 10 days later: never holds its low for 14 days
    ("2005-09-30", 290),                        # D: -4.9% dip (not an episode)
    ("2006-01-31", 320),                        # new record (peak of today's episode)
    ("2006-05-31", 280),                        # E: low, -12.5% from 320
    ("2006-06-20", 290),                        # today: 14 trading days after the low, -9.375% from 320, bounce +3.57%
]
LOWS_15 = ["2001-06-29", "2003-01-31"]


def planted_series() -> pd.Series:
    idx = pd.bdate_range(PLANTED[0][0], PLANTED[-1][0])
    pos = [idx.get_loc(pd.Timestamp(d)) for d, _ in PLANTED]
    vals = np.interp(np.arange(len(idx)), pos, [v for _, v in PLANTED])
    return pd.Series(vals, index=idx, name="sp500")


def random_walk(start="1950-01-03", end="2026-12-11", seed=1, drift=0.0003, vol=0.01) -> pd.Series:
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, len(idx))
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx, name="sp500").round(2)


def synthetic_world(seed=3) -> dict:
    """Plausible random data for every series the engine uses (for pipeline and schema tests)."""
    rng = np.random.default_rng(seed)
    d = {"sp500": random_walk(seed=seed)}
    bd = pd.bdate_range("1990-01-02", "2026-12-10")
    walk = lambda n, s, lo=0.2, hi=None, sd=0.05: pd.Series(np.clip(np.cumsum(rng.normal(0, sd, n)) + s, lo, hi), index=None)  # noqa: E731
    d["VIXCLS"] = pd.Series(np.clip(20 + np.cumsum(rng.normal(0, 1.2, len(bd))) * 0.3 + rng.normal(0, 3, len(bd)), 9, 80), index=bd).round(2)
    d["vix"] = d["VIXCLS"]
    for name, start, base, sd, lo in [("DGS10", "1962-01-02", 5, 0.05, 0.5), ("DGS2", "1976-06-01", 5, 0.05, 0.1),
                                      ("BAMLH0A0HYM2", "2023-12-12", 3.5, 0.05, 2.0), ("BAA10Y", "1986-01-02", 2.0, 0.04, 0.8),
                                      ("DCOILBRENTEU", "1987-05-20", 40, 1.0, 8), ("DCOILWTICO", "1986-01-02", 40, 1.0, 8)]:
        ix = pd.bdate_range(start, "2026-12-08" if "OIL" in name else "2026-12-10")
        d[name] = pd.Series(np.clip(base + np.cumsum(rng.normal(0, sd, len(ix))), lo, None), index=ix).round(2)
    ix = pd.bdate_range("1982-09-27", "2026-12-12")
    tgt = pd.Series(np.round(np.clip(np.cumsum(rng.choice([0, 0, 0, 0.25, -0.25], len(ix))) * 0.1 + 5, 0.25, 12) * 4) / 4, index=ix)
    d["DFEDTAR"] = tgt[tgt.index < "2008-12-16"]
    d["DFEDTARU"] = tgt[tgt.index >= "2008-12-16"]
    mi = lambda a, b: pd.date_range(a, b, freq="MS")  # noqa: E731
    m = mi("1946-01-01", "2026-11-01")
    d["WTISPLC"] = pd.Series(np.clip(20 * np.exp(np.cumsum(rng.normal(0.002, 0.07, len(m)))), 1, 150), index=m).round(2)
    m = mi("1947-01-01", "2026-11-01")
    d["CPIAUCSL"] = pd.Series(20 * np.exp(np.cumsum(rng.normal(0.003, 0.003, len(m)))), index=m).round(3)
    m = mi("1987-01-01", "2026-09-01")
    d["CSUSHPINSA"] = pd.Series(70 * np.exp(np.cumsum(rng.normal(0.003, 0.006, len(m)))), index=m).round(3)
    for name, start, base in [("UNRATE", "1948-01-01", 5), ("HOUST", "1959-01-01", 1300), ("MSACSR", "1963-01-01", 6)]:
        m = mi(start, "2026-10-01")
        d[name] = pd.Series(np.abs(base + np.cumsum(rng.normal(0, base * 0.02, len(m)))), index=m).round(2)
    m = mi("1939-01-01", "2026-11-01")
    d["PAYEMS"] = pd.Series(30000 + np.cumsum(rng.normal(100, 150, len(m))), index=m).round(0)
    w = pd.date_range("1971-04-02", "2026-12-10", freq="7D")
    d["MORTGAGE30US"] = pd.Series(np.clip(7 + np.cumsum(rng.normal(0, 0.05, len(w))), 2.5, 18), index=w).round(2)
    w = pd.date_range("1967-01-07", "2026-12-05", freq="7D")
    d["ICSA"] = pd.Series(np.abs(250000 + np.cumsum(rng.normal(0, 8000, len(w)))), index=w).round(0)
    return d


def csv_for(sid: str, s: pd.Series) -> str:
    return f"observation_date,{sid}\n" + "".join(f"{d:%Y-%m-%d},{v}\n" for d, v in s.items())


def yahoo_json(s: pd.Series) -> str:
    import json
    ts = [int(pd.Timestamp(d).timestamp()) + 14 * 3600 + 1800 for d in s.index]
    return json.dumps({"chart": {"result": [{"meta": {"gmtoffset": -18000}, "timestamp": ts,
                                              "indicators": {"quote": [{"close": [float(v) for v in s.to_numpy()]}]}}]}})


def cboe_vix_csv(s: pd.Series) -> str:
    return "DATE,OPEN,HIGH,LOW,CLOSE\n" + "".join(f"{d:%m/%d/%Y},{v:.6f},{v:.6f},{v:.6f},{v:.6f}\n" for d, v in s.items())


def cboe_spx_csv(s: pd.Series) -> str:
    return "DATE,SPX\n" + "".join(f"{d:%m/%d/%Y},{v:.6f}\n" for d, v in s.items())


# Banding test: today's episode (peak 320, low 280 = -12.5%, held 14 days) is the same as in PLANTED. Past episodes:
#   P  first held low -35.0%  -> already a bear market when matched: outside the band
#   Q  first held low -14.0%  -> inside the band (12.5 +/- 3.5 = 9.0..16.0, floored at 10)
#   R  first held low -18.0%  -> outside the band
#   S  only -10.8%            -> never reaches today's depth, so not an analog at all
BANDED = [
    ("2000-01-03", 100), ("2000-12-29", 200), ("2001-06-29", 130),   # P: -35%
    ("2002-06-28", 210), ("2003-01-31", 180.6),                       # Q: -14.0%
    ("2004-01-30", 230), ("2004-06-30", 188.6),                       # R: -18.0%
    ("2005-06-30", 260), ("2005-09-30", 232.0),                       # S: -10.8%
    ("2006-01-31", 320), ("2006-05-31", 280), ("2006-06-20", 290),   # today
]


def banded_series() -> pd.Series:
    idx = pd.bdate_range(BANDED[0][0], BANDED[-1][0])
    pos = [idx.get_loc(pd.Timestamp(d)) for d, _ in BANDED]
    return pd.Series(np.interp(np.arange(len(idx)), pos, [v for _, v in BANDED]), index=idx, name="sp500")
