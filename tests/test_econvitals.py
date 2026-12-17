"""Parse a saved copy of econvitals.org (data cells only, as rendered by headless Chromium)."""
import json
from datetime import datetime, timezone
from pathlib import Path

from scripts import econvitals as ev

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "econvitals_2026-12-16.html"
NOW = datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc)


def doc():
    return ev.build(FIXTURE.read_text(encoding="utf-8"), "", now=NOW)


def test_full_page_is_ok_and_json_serialisable():
    d = doc()
    assert d["status"] == "ok" and d["reason"] is None
    assert d["fetched_at"] == "2026-12-16T22:00:00Z"
    json.dumps(d)


def test_key_indicators():
    k = {i["label"]: i for i in doc()["key_indicators"]}
    assert len(k) == 12
    assert (k["Real GDP"]["number"], k["Real GDP"]["date"]) == (4.3, "Q3 2026")
    assert k["Payrolls"]["number"] == -6 and k["Payrolls"]["value"] == "-6k m/m"
    assert k["Fed funds target"]["value"] == "4.00–4.25%" and k["Fed funds target"]["number"] is None
    assert k["S&P 500"]["number"] == 6974 and k["S&P 500"]["date_iso"] == "2026-12-16"
    assert k["S&P 500"]["extra"] == ["+1.9% YTD"]


def test_gdp_nowcasts():
    n = {i["source"]: i for i in doc()["gdp_nowcasts"]}
    assert len(n) == 8
    assert n["Atlanta Fed GDPNow"]["number"] == 1.7 and n["Atlanta Fed GDPNow"]["date_iso"] == "2026-12-16"
    assert n["NY Fed Staff Nowcast"]["date_iso"] == "2026-12-11"
    assert n["Econvitals Composite"]["band"] == "± 1.1 pp"


def test_markets_table():
    rows = {r["name"]: r for r in doc()["markets"]}
    assert "Next meeting" not in rows  # Fed rows live under "fed"
    sp = rows["S&P 500"]
    assert sp["group"] == "Equities"
    assert (sp["latest"]["text"], sp["latest"]["num"]) == ("6,974", 6974.0)
    assert (sp["week_1"]["text"], sp["week_1"]["num"]) == ("−3.9%", -3.9)
    assert sp["ytd"]["num"] == 1.9
    assert rows["30-year mortgage"]["as_of"] == "Dec 10, 2026"
    assert rows["30-year mortgage"]["day_1"]["num"] is None  # printed as a dash


def test_fed_block():
    f = doc()["fed"]
    assert f["next_meeting"] == "Jan 27"
    assert f["hike_odds_cme"]["num"] == 83 and f["hike_odds_kalshi"]["num"] == 79
    assert f["year_end_implied_rate"] == {"text": "4.13%", "num": 4.13}
    assert (f["target_range"]["low"], f["target_range"]["high"]) == (4.0, 4.25)


def test_household_and_housing_finance():
    d = doc()
    hh = {r["name"]: r for r in d["household_finance"]["rows"]}
    assert d["household_finance"]["through"] == "Through Q3 2026" and len(hh) == 7
    assert hh["Interest payments, % of income"]["as_of"] == "Oct 2026"
    assert hh["Debt service ratio (%)"]["latest"]["num"] == 11.1
    hs = {r["name"]: r for r in d["housing_finance"]["rows"]}
    assert len(hs) == 4 and hs["30-year mortgage rate (%)"]["latest"]["num"] == 7.23


def test_sigma_readings():
    s = doc()["sigma"]
    assert s["activity"]["vs_history"]["number"] == -0.4  # printed with a unicode minus
    assert s["activity"]["vs_forecasts"]["number"] == 0.3
    assert s["inflation"]["vs_history"]["value"] == "+1.5 σ"
    assert s["inflation"]["vs_history"]["date_iso"] == "2026-12-11"


def test_missing_section_is_partial_not_an_error():
    html = FIXTURE.read_text(encoding="utf-8").replace('id="sec-gdp"', 'id="renamed"')
    d = ev.build(html, "", now=NOW)
    assert d["status"] == "partial" and "gdp_nowcasts" in d["reason"]
    assert d["key_indicators"] and d["fed"]  # the other sections are still written


def test_failed_render_is_partial():
    d = ev.build("", "render failed: net::ERR_NAME_NOT_RESOLVED", now=NOW)
    assert d["status"] == "partial" and "ERR_NAME_NOT_RESOLVED" in d["reason"]


def test_num_parsing():
    assert ev.num("−3.9%") == -3.9 and ev.num("$85") == 85 and ev.num("1,309") == 1309
    assert ev.num("–") is None and ev.num("4.00–4.25%") is None and ev.num("+72 bp YTD") == 72
