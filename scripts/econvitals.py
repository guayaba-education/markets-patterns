"""Parse the rendered econvitals.org page into out/econvitals.json.

The page is rendered by scripts/econvitals_render.mjs (headless Chromium); this module only
parses the saved DOM, so it is testable offline. It never raises: a failed render or a missing
section gives status "partial" with the reasons.

    python scripts/econvitals.py --html tmp/econvitals.html --reason tmp/econvitals.reason --out out/econvitals.json
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

URL = "https://econvitals.org"
MINUS = "\u2212"
DASHES = {"\u2013", "\u2014", "-", ""}


def clean(s):
    return re.sub(r"\s+", " ", (s or "").replace("\xa0", " ")).strip()


def num(text):
    """First plain number in the printed text (handles unicode minus, commas, %, $, bp, k, sigma).
    None for blanks/dashes and for ranges such as '4.00–4.25%'."""
    t = clean(text).replace(MINUS, "-")
    if t in DASHES:
        return None
    if re.match(r"^\$?[+-]?[\d.,]+%?\s*[\u2013]\s*[\d.,]+", t):
        return None
    m = re.search(r"[+-]?\d[\d,]*\.?\d*|[+-]?\.\d+", t)
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None


def val(text):
    return {"text": clean(text), "num": num(text)}


def iso_date(text):
    """'Dec 11, 2026', '12-16-26', '2026-12-16' -> '2026-12-16'; None if not a date."""
    t = clean(text)
    for fmt, pat in (("%b %d, %Y", r"[A-Z][a-z]{2} \d{1,2}, \d{4}"), ("%m-%d-%y", r"\d{2}-\d{2}-\d{2}"),
                     ("%Y-%m-%d", r"\d{4}-\d{2}-\d{2}")):
        m = re.search(pat, t)
        if m:
            try:
                return datetime.strptime(m.group(), fmt).strftime("%Y-%m-%d")
            except ValueError:
                pass
    return None


def own_text(td):
    """Cell text without the .mf-thru / .mf-rowsub annotations."""
    c = BeautifulSoup(str(td), "html.parser")
    for x in c.select(".mf-thru, .mf-rowsub"):
        x.decompose()
    return clean(c.get_text(" "))


def note(td, cls):
    x = td.select_one(cls)
    return clean(x.get_text()).lstrip("\u00b7 ").strip() if x else None


def key_indicators(soup):
    out = []
    for k in soup.select("#sec-quick_lookup .mf-kpi"):
        label, value = k.select_one(".label"), k.select_one(".value")
        if not (label and value):
            continue
        unit = value.select_one(".unit")
        date = k.select_one(".meta .date")
        extra = [clean(x.get_text()) for x in k.select(".meta > :not(.date)")]
        out.append({
            "label": clean(label.get_text()),
            "value": clean(value.get_text()),
            "number": num(value.get_text()),
            "unit": clean(unit.get_text()) if unit else None,
            "date": clean(date.get_text()) if date else None,
            "date_iso": iso_date(date.get_text()) if date else None,
            "extra": extra,
        })
    return out


def gdp_nowcasts(soup):
    out = []
    for t in soup.select("#sec-gdp .mf-tracker"):
        src, v = t.select_one(".src"), t.select_one(".val")
        if not (src and v):
            continue
        qtr = clean(t.select_one(".qtr").get_text()) if t.select_one(".qtr") else ""
        quarter, _, date = qtr.partition(" \u00b7 ")
        band = t.select_one(".band")
        out.append({
            "source": clean(src.get_text()),
            "value": clean(v.get_text()),
            "number": num(v.get_text()),
            "band": clean(band.get_text()) if band else None,
            "quarter": quarter or None,
            "date": date or None,
            "date_iso": iso_date(date),
        })
    return out


def markets(soup):
    table = soup.select_one("#sec-financial table.mf-table-grouped")
    rows, group = [], None
    if not table:
        return rows
    for tr in table.select("tbody tr"):
        if "mf-subhead" in (tr.get("class") or []):
            group = clean(tr.get_text())
            continue
        tds = tr.find_all("td")
        if len(tds) < 5:
            continue
        rows.append({
            "group": group,
            "name": own_text(tds[0]),
            "as_of": note(tds[0], ".mf-thru"),
            "latest": val(tds[1].get_text()),
            "day_1": val(tds[2].get_text()),
            "week_1": val(tds[3].get_text()),
            "ytd": val(tds[4].get_text()),
        })
    return rows


def fed(soup, market_rows):
    sec = soup.select_one("#sec-fed")
    if not sec:
        return {}
    stats = {}
    for s in sec.select(".mf-fed-strip .mf-stat"):
        lab = s.select_one(".label")
        if lab:
            stats[clean(lab.get_text()).lower()] = s
    def stat(name):
        s = stats.get(name)
        return (clean(s.select_one(".value").get_text()), clean(s.select_one(".sub").get_text()) if s.select_one(".sub") else "") if s else (None, None)
    target, target_sub = stat("target range")
    cme, cme_sub = stat("next meeting")
    ye, ye_sub = stat("year-end implied")
    moves, moves_sub = stat("moves priced, year-end")
    kalshi_row = soup.select_one("#sec-financial tr.mf-fedrow .mf-nmhike")
    kalshi = clean(kalshi_row.get_text()) if kalshi_row else None
    meeting = re.search(r"at the (.+?) meeting", cme_sub or "")
    delta = sec.select_one(".mf-fed-strip .delta")
    out = {
        "target_range": {"text": target, "low": None, "high": None, "as_of": target_sub},
        "next_meeting": meeting.group(1) if meeting else None,
        "hike_odds_cme": val(cme) if cme else None,
        "hike_odds_kalshi": val(kalshi) if kalshi else None,
        "year_end_implied_rate": val(ye) if ye else None,
        "year_end_modal": ye_sub or None,
        "year_end_change_1w": clean(delta.get_text()) if delta else None,
        "moves_priced_year_end": val(moves) if moves else None,
    }
    if target:
        nums = [float(x) for x in re.findall(r"\d+\.?\d*", target)]
        if len(nums) == 2:
            out["target_range"]["low"], out["target_range"]["high"] = nums
    fed_rows = [r for r in market_rows if r["group"] and r["group"].lower().startswith("fed")]
    out["market_table_rows"] = fed_rows
    return out


def finance_table(soup, title):
    for th in soup.select("table.mf-table thead th:first-child"):
        if clean(th.get_text()).lower() == title.lower():
            table = th.find_parent("table")
            cap = table.find_previous_sibling(class_="mf-table-cap")
            heads = [clean(x.get_text()) for x in table.select("thead th")]
            rows = []
            for tr in table.select("tbody tr"):
                tds = tr.find_all("td")
                if len(tds) < 3:
                    continue
                rows.append({
                    "name": own_text(tds[0]),
                    "as_of": note(tds[0], ".mf-thru"),
                    "latest": val(tds[1].get_text()),
                    "year_ago": val(tds[2].get_text()),
                })
            return {"through": clean(cap.get_text()) if cap else None, "columns": heads, "rows": rows}
    return None


def sigma(soup):
    grid = soup.select_one("#sec-surprise .mf-surprise-grid")
    if not grid:
        return {}
    tiles = grid.select(".mf-surprise-tile")
    heads = [clean(h.select_one(".h").get_text()) for h in grid.select(".mf-surprise-rowhead")]
    def tile(t):
        d = t.select_one(".date")
        return {
            "value": clean(t.select_one(".value").get_text()),
            "number": num(t.select_one(".value").get_text()),
            "read": clean(t.select_one(".read").get_text()) if t.select_one(".read") else None,
            "date": clean(d.get_text()) if d else None,
            "date_iso": iso_date(d.get_text()) if d else None,
        } if t.select_one(".value") else None
    out = {}
    for i, name in enumerate(heads):
        pair = tiles[2 * i: 2 * i + 2]
        if len(pair) == 2:
            out[name.lower()] = {"vs_history": tile(pair[0]), "vs_forecasts": tile(pair[1])}
    return out


def parse(html):
    """Returns (data, missing). Each section is isolated so one failure leaves the rest."""
    soup = BeautifulSoup(html, "html.parser")
    data, missing = {}, []

    def run(name, fn, ok=lambda v: bool(v)):
        try:
            v = fn()
        except Exception as e:  # noqa: BLE001 - a parse bug must not fail the workflow
            missing.append(f"{name}: parse error {type(e).__name__}: {e}")
            data[name] = None
            return None
        data[name] = v
        if not ok(v):
            missing.append(f"{name}: section missing or empty")
        return v

    run("key_indicators", lambda: key_indicators(soup))
    run("gdp_nowcasts", lambda: gdp_nowcasts(soup))
    rows = run("markets", lambda: markets(soup)) or []
    data["markets"] = [r for r in rows if not (r["group"] or "").lower().startswith("fed")]
    run("fed", lambda: fed(soup, rows), ok=lambda v: bool(v and v.get("hike_odds_cme") and v.get("year_end_implied_rate")))
    run("household_finance", lambda: finance_table(soup, "Household finance"), ok=lambda v: bool(v and v["rows"]))
    run("housing_finance", lambda: finance_table(soup, "Housing finance"), ok=lambda v: bool(v and v["rows"]))
    run("sigma", lambda: sigma(soup), ok=lambda v: bool(v.get("activity") and v.get("inflation")))
    if data["fed"] and data["fed"].get("hike_odds_kalshi") is None:
        missing.append("fed: Kalshi hike odds missing")
    return data, missing


def build(html, render_reason="", now=None):
    now = now or datetime.now(timezone.utc)
    reasons = [r for r in re.split(r"; ", render_reason or "") if r]
    data, missing = {}, []
    if html and html.strip():
        try:
            data, missing = parse(html)
        except Exception as e:  # noqa: BLE001
            reasons.append(f"parse failed: {type(e).__name__}: {e}")
    else:
        reasons.append("no page content captured")
    reasons += missing
    return {
        "source": URL,
        "fetched_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "ok" if not reasons else "partial",
        "reason": "; ".join(reasons) if reasons else None,
        **data,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", default="tmp/econvitals.html")
    ap.add_argument("--reason", default="tmp/econvitals.reason")
    ap.add_argument("--out", default="out/econvitals.json")
    a = ap.parse_args()
    html = reason = ""
    try:
        html = Path(a.html).read_text(encoding="utf-8")
    except OSError:
        pass
    try:
        reason = Path(a.reason).read_text(encoding="utf-8")
    except OSError:
        pass
    out = Path(a.out)
    try:
        doc = build(html, reason)
    except Exception as e:  # noqa: BLE001
        doc = {"source": URL, "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "status": "partial", "reason": f"unexpected error: {type(e).__name__}: {e}"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"econvitals: status={doc['status']}" + (f" ({doc['reason']})" if doc.get("reason") else ""))


if __name__ == "__main__":
    main()
