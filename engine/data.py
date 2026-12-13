"""Download, cache and merge the public data. No keys, no paid sources.

Every raw series is cached as data/cache/<name>.csv (date,value) and merged on every download
(new values win, old rows are kept), so history survives a source outage and also accumulates
past any rolling window a source applies.
"""
from __future__ import annotations

import io
import json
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

STOOQ_URL = "https://stooq.com/q/d/l/?s=^spx&i=d"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?period1=-631152000&period2={p2}&interval=1d"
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
                time.sleep(2 * (attempt + 1))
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


def parse_yahoo(text: str) -> pd.Series:
    res = json.loads(text)["chart"]["result"][0]
    off = res.get("meta", {}).get("gmtoffset", 0) or 0
    ts = pd.to_datetime([t + off for t in res["timestamp"]], unit="s").normalize()
    close = res["indicators"]["quote"][0]["close"]
    s = pd.Series(close, index=ts, dtype="float64", name="sp500").dropna()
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
def load_sp500(fetch, cache_dir: Path, now_ts: float | None = None):
    """Stooq first, then Yahoo (long history), then FRED SP500 (about 10 years, appended onto the cache)."""
    p2 = int((now_ts or time.time()) + 86400 * 2)
    attempts = [
        ("stooq", STOOQ_URL, parse_stooq),
        ("yahoo", YAHOO_URL.format(p2=p2), parse_yahoo),
        ("fred-SP500", FRED_URL.format(id="SP500"), lambda t: parse_fred(t, "SP500")),
    ]
    errors = []
    for label, url, parser in attempts:
        try:
            s = parser(fetch(url))
            merged = merge_cache("sp500", s, cache_dir)
            note = f"ok via {label}" + (f" (failed first: {'; '.join(errors)})" if errors else "")
            return merged, {"ok": True, "reason": None, "detail": note, "source": label}
        except Exception as e:  # noqa: BLE001
            errors.append(f"{label}: {str(e)[:160]}")
    cached = read_cache("sp500", cache_dir)
    return cached, {"ok": False, "reason": "all S&P 500 sources failed: " + "; ".join(errors),
                    "detail": "using cache", "source": None}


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
    if "DFEDTARU" in data and "DFEDTAR" in data:
        data["fedtarget"] = stitch_fed_target(data["DFEDTARU"], data["DFEDTAR"])
    status["fedtarget"] = {"ok": "fedtarget" in data, "reason": None, "detail": "stitched"}
    return data, status
