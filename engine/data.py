"""Download, cache and merge the public data. No keys, no paid sources.

Every raw series is cached as data/cache/<name>.csv (date,value) and merged on every download
(new values win, old rows are kept), so history survives a source outage and also accumulates
past any rolling window a source applies.
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.request
from pathlib import Path

import pandas as pd

# FRED stalls or drops connections for browser-like User-Agents and answers the stock urllib one; Yahoo wants a browser-like one.
BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"

# The 17 series asked for, plus two supplementary ones (see README "Decisions"):
#   WTISPLC  - monthly WTI back to 1946 (daily WTI only starts in 1986), used for T7 before 1987
#   BAA10Y   - Moody's Baa minus 10y Treasury back to 1986; FRED now serves the high-yield OAS for ~3 years only
FRED_REQUESTED = [
    "VIXCLS", "DGS10", "DGS2", "BAMLH0A0HYM2", "DFEDTARU", "DFEDTAR", "DCOILBRENTEU", "DCOILWTICO",
    "MORTGAGE30US", "CSUSHPINSA", "CPIAUCSL", "UNRATE", "PAYEMS", "ICSA", "HOUST", "MSACSR",
]
FRED_SUPPLEMENTARY = ["WTISPLC", "BAA10Y"]
FRED_IDS = FRED_REQUESTED + FRED_SUPPLEMENTARY

# Stooq serves a JavaScript bot challenge instead of CSV, so it is off by default. Code kept; set ENABLE_STOOQ=1 to try it first.
ENABLE_STOOQ = os.environ.get("ENABLE_STOOQ", "0") == "1"
# Yahoo answers HTTP 429 from GitHub Actions, so it is optional and off by default (ENABLE_YAHOO=1 adds it as the last source).
ENABLE_YAHOO = os.environ.get("ENABLE_YAHOO", "0") == "1"
CBOE_VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"  # redirects to cdn-api.cboe.com
CBOE_SPX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv"
CBOE_WINDOW_DAYS = 30      # only the last 30 days of Cboe's SPX file are used (it has a few wrong closes in older years)
CROSSCHECK_DAYS = 20
CROSSCHECK_TOL = 0.05

STOOQ_URL = "https://stooq.com/q/d/l/?s=^spx&i=d"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?period1=-631152000&period2={p2}&interval=1d"
YAHOO_VIX_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%5EVIX?period1=-631152000&period2={p2}&interval=1d"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"


def http_get(url: str, timeout: int = 45, retries: int = 4) -> str:
    last = None
    for attempt in range(retries):
        try:
            headers = {} if "stlouisfed.org" in url else {"User-Agent": BROWSER_UA}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001 - any failure is a failed download
            last = e
            if attempt < retries - 1:
                # HTTP 429 (rate limit) needs a longer pause than a network blip
                time.sleep((20 if "429" in str(e) else 2) * (attempt + 1))
    raise RuntimeError(f"{type(last).__name__}: {last}")


# ---------------------------------------------------------------- parsers
def parse_fred(text: str, sid: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] != 2 or sid not in df.columns:
        raise ValueError(f"unexpected FRED response for {sid}: {text[:80]!r}")
    s = pd.Series(pd.to_numeric(df[sid], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df.iloc[:, 0]), name=sid).dropna()
    if s.empty:
        raise ValueError(f"FRED {sid} returned no observations")
    return s.sort_index()


def parse_stooq(text: str) -> pd.Series:
    if not text.lstrip().lower().startswith("date,"):
        raise ValueError(f"Stooq did not return CSV (bot challenge or block): {text[:60]!r}")
    df = pd.read_csv(io.StringIO(text))
    s = pd.Series(pd.to_numeric(df["Close"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df["Date"]), name="sp500").dropna()
    if len(s) < 100:
        raise ValueError("Stooq returned too few rows")
    return s.sort_index().round(2)


def _cboe(text: str, col: str, name: str) -> pd.Series:
    if not text.lstrip().upper().startswith("DATE,"):
        raise ValueError(f"Cboe did not return CSV: {text[:60]!r}")
    df = pd.read_csv(io.StringIO(text))
    if col not in df.columns:
        raise ValueError(f"Cboe file has no {col} column: {list(df.columns)}")
    s = pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df["DATE"], format="%m/%d/%Y"), name=name).dropna()
    s = s[s.index.dayofweek < 5]  # Cboe's SPX file has a stray Sunday row (2026-12-06) duplicating Friday's close
    if len(s) < 100:
        raise ValueError("Cboe returned too few rows")
    return s.sort_index().round(2)


def parse_cboe_vix(text: str) -> pd.Series:
    return _cboe(text, "CLOSE", "vix")


def parse_cboe_spx(text: str) -> pd.Series:
    return _cboe(text, "SPX", "sp500")


def parse_yahoo(text: str, name: str = "sp500") -> pd.Series:
    res = json.loads(text)["chart"]["result"][0]
    off = res.get("meta", {}).get("gmtoffset", 0) or 0
    ts = pd.to_datetime([t + off for t in res["timestamp"]], unit="s").normalize()
    close = res["indicators"]["quote"][0]["close"]
    s = pd.Series(close, index=ts, dtype="float64", name=name).dropna()
    s = s[~s.index.duplicated(keep="last")]
    if len(s) < 100:
        raise ValueError("Yahoo returned too few rows")
    return s.sort_index().round(2)


# ---------------------------------------------------------------- cache
def read_cache(name: str, cache_dir: Path) -> pd.Series | None:
    p = Path(cache_dir) / f"{name}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return pd.Series(df["value"].to_numpy(float), index=pd.to_datetime(df["date"]), name=name).sort_index()


def merge_cache(name: str, new: pd.Series | None, cache_dir: Path) -> pd.Series | None:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    old = read_cache(name, cache_dir)
    if new is None:
        return old
    merged = new if old is None else new.combine_first(old)
    merged = merged.sort_index().rename(name)
    p = cache_dir / f"{name}.csv"
    text = "date,value\n" + "".join(f"{d:%Y-%m-%d},{v!r}\n" for d, v in merged.items())
    if not p.exists() or p.read_text() != text:
        p.write_text(text)
    return merged


# ---------------------------------------------------------------- loading
def _fred_sp500(fetch):
    return parse_fred(fetch(FRED_URL.format(id="SP500")), "SP500")


def crosscheck(new: pd.Series, ref: pd.Series, n: int = CROSSCHECK_DAYS):
    """Max absolute difference over the last n dates both series have; None if fewer than 5 dates in common."""
    common = new.index.intersection(ref.index)[-n:]
    if len(common) < 5:
        return None
    return float((new[common] - ref[common]).abs().max())


def pick_source(fresh: dict, order: list, combined: pd.Series):
    """Highest-priority source (in `order`) among those downloaded this run whose latest bar equals the combined latest bar."""
    last = combined.index[-1]
    for k in order:
        if k in fresh and fresh[k].index[-1] == last:
            return k
    return next((k for k in order if k in fresh), None)


def load_sp500(fetch, cache_dir: Path, now_ts: float | None = None):
    """Priority: Cboe (same day, recent window only, cross-checked against FRED), FRED SP500, Yahoo (off by default).

    Every enabled source is tried so that a source that has not posted today's bar yet cannot hide a newer bar from another.
    The long history (1950 on) lives in data/cache/sp500.csv; sources only add or refresh recent days
    (Cboe's SPX file starts in 1975 and has a few wrong historical closes, so only its last 30 days are used).
    """
    p2 = int((now_ts or time.time()) + 86400 * 2)
    order = (["stooq"] if ENABLE_STOOQ else []) + ["cboe", "fred-SP500"] + (["yahoo", "yahoo-q2"] if ENABLE_YAHOO else [])
    fresh, errors, notes = {}, [], []
    fred_s = None
    fred_err = None
    try:
        fred_s = _fred_sp500(fetch)
    except Exception as e:  # noqa: BLE001
        fred_err = str(e)[:160]
    for label in order:
        try:
            if label == "stooq":
                s = parse_stooq(fetch(STOOQ_URL))
            elif label == "cboe":
                full = parse_cboe_spx(fetch(CBOE_SPX_URL))
                s = full[full.index >= full.index[-1] - pd.Timedelta(days=CBOE_WINDOW_DAYS)]
                if fred_s is None:
                    notes.append("cboe cross-check vs FRED SP500 unavailable")
                else:
                    diff = crosscheck(s, fred_s)
                    if diff is not None and diff > CROSSCHECK_TOL:
                        raise ValueError(f"disagrees with FRED SP500 by {diff:.2f} on the last {CROSSCHECK_DAYS} common days")
                    notes.append("cboe matches FRED SP500 within 0.05 on the last 20 common days" if diff is not None
                                 else "cboe cross-check: too few common days")
            elif label == "fred-SP500":
                if fred_s is None:
                    raise RuntimeError(fred_err)
                s = fred_s
            else:
                host = "query2" if label.endswith("q2") else "query1"
                s = parse_yahoo(fetch(YAHOO_URL.format(p2=p2).replace("query1", host)))
            fresh[label] = s
        except Exception as e:  # noqa: BLE001
            errors.append(f"{label}: {str(e)[:160]}")
    for label in reversed(order):  # lowest priority first, so higher-priority values win on the same date
        if label in fresh:
            merged = merge_cache("sp500", fresh[label], cache_dir)
    if not fresh:
        cached = read_cache("sp500", cache_dir)
        return cached, {"ok": False, "reason": "all S&P 500 sources failed: " + "; ".join(errors), "detail": "using cache", "source": None}
    src = pick_source(fresh, order, merged)
    parts = [f"{k} through {fresh[k].index[-1]:%Y-%m-%d}" for k in order if k in fresh]
    detail = f"{src} (latest bar {merged.index[-1]:%Y-%m-%d}); " + "; ".join(parts)
    if notes:
        detail += "; " + "; ".join(notes)
    if errors:
        detail += "; failed: " + "; ".join(errors)
    return merged, {"ok": True, "reason": None, "detail": detail, "source": src}


def combine_priority(series: list):
    """series: [(name, Series|None)] in priority order; the first source with a date wins, later ones fill the rest."""
    out = None
    for _, s in series:
        if s is None:
            continue
        out = s if out is None else out.combine_first(s)
    return None if out is None else out.sort_index().rename("vix")


def load_vix(fetch, cache_dir: Path, fred, fred_ok: bool, fred_reason, now_ts: float | None = None):
    """VIX priority: Cboe (same day), FRED VIXCLS (lags a day), Yahoo ^VIX (off by default). Records source and date used."""
    p2 = int((now_ts or time.time()) + 86400 * 2)
    fresh, errors = {}, []
    try:
        s = parse_cboe_vix(fetch(CBOE_VIX_URL))
        merge_cache("vix_cboe", s, cache_dir)
        fresh["cboe"] = s
    except Exception as e:  # noqa: BLE001
        errors.append(f"cboe: {str(e)[:160]}")
    if fred_ok and fred is not None:
        fresh["fred-VIXCLS"] = fred
    else:
        errors.append(f"fred-VIXCLS: {fred_reason}")
    if ENABLE_YAHOO:
        for host in ("query1", "query2"):
            try:
                y = parse_yahoo(fetch(YAHOO_VIX_URL.format(p2=p2).replace("query1", host)), "vix")
                merge_cache("vix_yahoo", y, cache_dir)
                fresh["yahoo"] = y
                break
            except Exception as e:  # noqa: BLE001
                errors.append(f"yahoo-{host}: {str(e)[:140]}")
    order = ["cboe", "fred-VIXCLS", "yahoo"]
    combined = combine_priority([("cboe", read_cache("vix_cboe", cache_dir)), ("fred", fred), ("yahoo", read_cache("vix_yahoo", cache_dir))])
    if not fresh or combined is None:
        return combined, {"ok": False, "source": None, "detail": "using cache",
                          "reason": "VIX unavailable: " + "; ".join(errors)}
    src = pick_source(fresh, order, combined)
    parts = [f"{k} through {fresh[k].index[-1]:%Y-%m-%d}" for k in order if k in fresh]
    detail = f"{src} (latest bar {combined.index[-1]:%Y-%m-%d}); " + "; ".join(parts)
    if errors:
        detail += "; failed: " + "; ".join(errors)
    return combined, {"ok": True, "reason": None, "detail": detail, "source": src}


def refresh_market(data: dict, status: dict, cache_dir: Path, fetch=http_get, now_ts: float | None = None):
    """Reload only the same-day sources (S&P 500 and VIX); used while waiting for today's bar."""
    s, st = load_sp500(fetch, Path(cache_dir), now_ts)
    if s is not None:
        data["sp500"] = s
    status["sp500"] = st
    v, vst = load_vix(fetch, Path(cache_dir), data.get("VIXCLS"), status["VIXCLS"]["ok"], status["VIXCLS"]["reason"], now_ts)
    if v is not None:
        data["vix"] = v
    status["vix"] = vst


def load_fred(sid: str, fetch, cache_dir: Path):
    try:
        s = parse_fred(fetch(FRED_URL.format(id=sid)), sid)
        merged = merge_cache(sid, s, cache_dir)
        return merged, {"ok": True, "reason": None, "detail": "ok via FRED", "source": "fred"}
    except Exception as e:  # noqa: BLE001
        return read_cache(sid, cache_dir), {"ok": False, "reason": f"FRED {sid} download failed: {str(e)[:200]}",
                                           "detail": "using cache", "source": None}


def stitch_fed_target(upper: pd.Series, old: pd.Series) -> pd.Series:
    """DFEDTAR (single target, to 2008-12-15) followed by DFEDTARU (upper bound, from 2008-12-16)."""
    cut = pd.Timestamp("2008-12-16")
    return pd.concat([old[old.index < cut], upper[upper.index >= cut]]).sort_index().rename("fedtarget")


def load_all(cache_dir: Path, fetch=http_get, now_ts: float | None = None):
    """Returns (data, status). status[name] = {ok, reason, detail}; data may lack a name if no cache exists."""
    cache_dir = Path(cache_dir)
    data, status = {}, {}
    s, st = load_sp500(fetch, cache_dir, now_ts)
    if s is not None:
        data["sp500"] = s
    status["sp500"] = st
    for sid in FRED_IDS:
        s, st = load_fred(sid, fetch, cache_dir)
        if s is not None:
            data[sid] = s
        status[sid] = st
    v, vst = load_vix(fetch, cache_dir, data.get("VIXCLS"), status["VIXCLS"]["ok"], status["VIXCLS"]["reason"], now_ts)
    if v is not None:
        data["vix"] = v
    status["vix"] = vst
    if "DFEDTARU" in data and "DFEDTAR" in data:
        data["fedtarget"] = stitch_fed_target(data["DFEDTARU"], data["DFEDTAR"])
    status["fedtarget"] = {
        "ok": status["DFEDTARU"]["ok"] and status["DFEDTAR"]["ok"],
        "reason": "; ".join(x for x in (status["DFEDTARU"]["reason"], status["DFEDTAR"]["reason"]) if x) or None,
        "detail": "stitched",
    }
    return data, status


def load_cache_only(cache_dir: Path):
    data, status = {}, {}
    for name in ["sp500"] + FRED_IDS:
        s = read_cache(name, cache_dir)
        if s is not None:
            data[name] = s
        status[name] = {"ok": s is not None, "reason": None if s is not None else "no cache", "detail": "cache only"}
    v = combine_priority([("cboe", read_cache("vix_cboe", cache_dir)), ("fred", data.get("VIXCLS")),
                          ("yahoo", read_cache("vix_yahoo", cache_dir))])
    if v is not None:
        data["vix"] = v
    status["vix"] = {"ok": v is not None, "reason": None if v is not None else "no cache", "source": "cache",
                     "detail": f"cache only, through {v.index[-1]:%Y-%m-%d}" if v is not None else "no cache"}
    if "DFEDTARU" in data and "DFEDTAR" in data:
        data["fedtarget"] = stitch_fed_target(data["DFEDTARU"], data["DFEDTAR"])
    status["fedtarget"] = {"ok": "fedtarget" in data, "reason": None, "detail": "stitched"}
    return data, status
