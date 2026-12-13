"""T12 Macro snapshot."""
import pandas as pd

from engine.common import asof_value, block, clean, iso, pct_rank

ID = "T12"
TITLE = "Macro snapshot"
NEEDS = ["DGS10", "DGS2", "vix", "BAMLH0A0HYM2", "DFEDTARU", "DFEDTAR", "DCOILBRENTEU", "DCOILWTICO", "MORTGAGE30US",
         "CSUSHPINSA", "CPIAUCSL", "UNRATE", "PAYEMS", "ICSA", "HOUST", "MSACSR", "WTISPLC", "BAA10Y"]
PARTIAL_OK = True  # a failed series keeps its cached value and is flagged stale; the rest still refreshes
SERIES = NEEDS


def snap(s):
    s = s.dropna()
    last = s.iloc[-1]
    prev = asof_value(s, s.index[-1] - pd.Timedelta(days=365))
    return {"asof": iso(s.index[-1]), "value": clean(last, 4), "year_ago_value": clean(prev, 4),
            "change_1y": clean(last - prev, 4) if prev is not None else None,
            "change_1y_pct": clean((last / prev - 1) * 100, 2) if prev not in (None, 0) else None,
            "percentile": pct_rank(s.to_numpy(), last), "history_starts": iso(s.index[0]), "observations": int(len(s))}


def compute(D):
    stale = D.get("_stale", {})
    series = {}
    for sid in SERIES:
        key = "vix" if sid == "vix" else sid
        if key in D and len(D[key].dropna()):
            name = "VIXCLS" if sid == "vix" else sid  # the dashboard keeps the FRED id; the value comes from Yahoo ^VIX when available
            series[name] = snap(D[key])
            series[name]["stale_reason"] = stale.get(key)
            if sid == "vix":
                series[name]["source_detail"] = D.get("_sources", {}).get("vix")
    derived = {}
    if "DGS10" in D and "DGS2" in D:
        sp = (D["DGS10"] - D["DGS2"]).dropna()
        if len(sp):
            derived["curve_10y_minus_2y"] = snap(sp)
    if "PAYEMS" in D:
        ch = D["PAYEMS"].dropna().diff().dropna()
        avg = ch.rolling(3).mean().dropna()
        derived["payrolls_3m_avg_change_thousands"] = {
            "asof": iso(ch.index[-1]), "value": clean(avg.iloc[-1], 1), "latest_month_change": clean(ch.iloc[-1], 1),
            "last_3_changes": [clean(v, 1) for v in ch.iloc[-3:]], "percentile": pct_rank(avg.to_numpy(), avg.iloc[-1])}
    if "fedtarget" in D:
        derived["fed_target_stitched"] = snap(D["fedtarget"])
    parts = []
    if "curve_10y_minus_2y" in derived:
        parts.append(f"10y-2y {derived['curve_10y_minus_2y']['value']:+.2f} pp")
    if "payrolls_3m_avg_change_thousands" in derived:
        parts.append(f"payrolls 3-month average {derived['payrolls_3m_avg_change_thousands']['value']:+,.0f}k")
    for sid, lab in (("UNRATE", "unemployment"), ("MORTGAGE30US", "30y mortgage"), ("VIXCLS", "VIX"), ("BAMLH0A0HYM2", "HY spread")):
        if sid in series:
            parts.append(f"{lab} {series[sid]['value']:g}")
    summary = f"{len(series)} macro series refreshed: " + ", ".join(parts) + "."
    stats = {"n": len(series), "dates": [], "hit_rate": None, "median": None, "mean": None, "best": None, "worst": None,
             "label": "not applicable (snapshot)", "hit_definition": "not applicable"}
    method = ("Each series: latest non-missing value and its date; value 365 days earlier (last observation on or before that day) for the 1-year "
              "change in units and percent; percentile = share of the series' own cached history at or below the latest value. 10y minus 2y uses "
              "dates where both exist. Payroll change = month-over-month difference of PAYEMS (thousands); the 3-month figure is the mean of the "
              "last three changes. A series whose download failed keeps its cached values and carries a stale_reason.")
    return block(ID, TITLE, {"series": series, "derived": derived}, summary, stats, [], method, ["FRED (series ids as keys)"])
