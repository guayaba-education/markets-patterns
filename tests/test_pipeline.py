"""Schema, stale handling and fallbacks, run through the real engine on synthetic data."""
import json
import pandas as pd
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from engine import data as datamod
from engine import run
from tests.synth import cboe_spx_csv, cboe_vix_csv, csv_for, synthetic_world, yahoo_json

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 11, 21, 20, tzinfo=timezone.utc)
TODAY = date(2026, 12, 11)
STATS_KEYS = {"n", "dates", "hit_rate", "median", "mean", "best", "worst"}


def validate(out):
    assert set(["generated_at", "data_asof", "stale", "blocks"]) <= set(out)
    datetime.strptime(out["generated_at"], "%Y-%m-%dT%H:%M:%SZ")
    assert isinstance(out["data_asof"], dict) and "sp500" in out["data_asof"]
    for d in out["data_asof"].values():
        datetime.strptime(d, "%Y-%m-%d")
    for s in out["stale"]:
        assert set(["block", "reason"]) <= set(s)
    assert [b["id"] for b in out["blocks"]] == [f"T{i}" for i in range(1, 13)]
    for b in out["blocks"]:
        assert set(["id", "title", "today", "summary", "stats", "cases", "method", "sources"]) <= set(b), b["id"]
        assert isinstance(b["summary"], str) and b["summary"] and isinstance(b["method"], str)
        assert isinstance(b["sources"], list) and isinstance(b["today"], dict) and isinstance(b["cases"], list)
        st = b["stats"]
        if st is None:
            continue
        assert STATS_KEYS <= set(st), b["id"]
        if b["id"] != "T12":  # the snapshot counts series, it has no case dates
            assert st["n"] == len(st["dates"])
        if st["n"] < 5:
            assert st["hit_rate"] is None, f"{b['id']}: hit rate shown with n<5"
            if st["n"] > 0:
                assert st["label"] == "too few cases" or b["id"] == "T12"
        for c in b["cases"]:
            datetime.strptime(c["date"], "%Y-%m-%d")
        for sub in (b.get("stats_by_horizon") or {}).values():
            assert STATS_KEYS <= set(sub)
            if sub["n"] < 5:
                assert sub["hit_rate"] is None
    json.dumps(out, allow_nan=False)


def make_fetch(world, fail=(), yahoo_vix=None, log=None, cboe_vix=None, cboe_spx=None, fred_sp500=None):
    def fetch(url):
        if log is not None:
            log.append(url)
        if "cboe.com" in url:
            if "VIX_History" in url and cboe_vix is not None:
                return cboe_vix_csv(cboe_vix)
            if "SPX_History" in url and cboe_spx is not None:
                return cboe_spx_csv(cboe_spx)
            raise RuntimeError("blocked")
        if "yahoo" in url and "%5EVIX" in url and yahoo_vix is not None:
            return yahoo_json(yahoo_vix)
        if "fredgraph" in url:
            sid = url.split("id=")[1]
            if sid in fail:
                raise RuntimeError("simulated outage")
            if sid == "SP500":
                return csv_for("SP500", (fred_sp500 if fred_sp500 is not None else world["sp500"]).iloc[-2500:])
            return csv_for(sid, world[sid])
        raise RuntimeError("blocked")  # Stooq and Yahoo are not used by default
    return fetch


@pytest.fixture(scope="module")
def world():
    return synthetic_world()


def test_schema_on_synthetic_run(tmp_path, world):
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world))
    out = run.build(data, status, None, NOW, TODAY)
    validate(out)
    assert out["stale"] == []


def test_failed_download_marks_block_stale_and_keeps_yesterday(tmp_path, world):
    cache = tmp_path / "cache"
    data, status = datamod.load_all(cache, make_fetch(world))
    prev = run.build(data, status, None, NOW, TODAY)
    for b in prev["blocks"]:
        if b["id"] == "T4":
            b["summary"] = "YESTERDAY'S T4 SUMMARY"
            b["today"] = {"vix": 123.0}
    data2, status2 = datamod.load_all(cache, make_fetch(world, fail={"VIXCLS"}))
    out = run.build(data2, status2, prev, NOW, TODAY)
    validate(out)
    t4 = next(b for b in out["blocks"] if b["id"] == "T4")
    assert t4["summary"] == "YESTERDAY'S T4 SUMMARY" and t4["today"] == {"vix": 123.0}
    reasons = {s["block"]: s["reason"] for s in out["stale"]}
    assert "T4" in reasons and "VIXCLS" in reasons["T4"]
    assert t4["stale"] and "VIXCLS" in t4["stale"]
    # a block that does not depend on VIX is still recomputed, and the run did not fail
    t1 = next(b for b in out["blocks"] if b["id"] == "T1")
    assert t1["stale"] is None and "S&P" in t1["summary"]
    # T12 (snapshot) still refreshes everything else and flags the one series
    t12 = next(b for b in out["blocks"] if b["id"] == "T12")
    assert t12["today"]["series"]["VIXCLS"]["stale_reason"] and t12["today"]["series"]["DGS10"]["stale_reason"] is None


def test_all_sp500_sources_failing_keeps_cache_and_flags(tmp_path, world):
    cache = tmp_path / "cache"
    data, status = datamod.load_all(cache, make_fetch(world))
    prev = run.build(data, status, None, NOW, TODAY)
    data2, status2 = datamod.load_all(cache, make_fetch(world, fail={"SP500"}))
    assert status2["sp500"]["ok"] is False and "sp500" in data2
    out = run.build(data2, status2, prev, NOW, TODAY)
    validate(out)
    assert any(s["block"] == "T1" for s in out["stale"])


def test_sp500_not_updated_for_today(tmp_path, world):
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world))
    out = run.build(data, status, None, NOW, date(2026, 12, 14))
    assert any(s["reason"] == "sp500 not updated for today" for s in out["stale"])


def test_long_history_kept_when_only_recent_source_works(tmp_path, world):
    cache = tmp_path / "cache"
    datamod.merge_cache("sp500", world["sp500"], cache)  # committed long history
    data, status = datamod.load_all(cache, make_fetch(world))
    assert status["sp500"]["ok"] and data["sp500"].index[0] == world["sp500"].index[0]


def test_unchanged_run_does_not_rewrite_outputs(tmp_path, world):
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world))
    out = run.build(data, status, None, NOW, TODAY)
    assert run.write_outputs(out, tmp_path / "out", None) is True
    prev = json.loads((tmp_path / "out" / "patterns.json").read_text())
    later = run.build(data, status, prev, datetime(2026, 12, 11, 22, 0, tzinfo=timezone.utc), TODAY)
    assert run.write_outputs(later, tmp_path / "out", prev) is False
    assert (tmp_path / "out" / "SUMMARY.md").read_text().count("\n") >= 12


def test_committed_output_schema():
    p = ROOT / "out" / "patterns.json"
    if not p.exists():
        pytest.skip("no committed output yet")
    validate(json.loads(p.read_text()))


def _extend(s, value, n=1):
    idx = pd.bdate_range(s.index[-1] + pd.offsets.BDay(1), periods=n)
    return pd.concat([s, pd.Series(value, index=idx)])


def test_cboe_gives_same_day_sp500_and_vix(tmp_path, world):
    v = world["VIXCLS"]
    vix_new = _extend(v, 23.25)                                        # Cboe has the Dec 11 VIX close, FRED does not
    sp_new = _extend(world["sp500"].iloc[:-1], float(world["sp500"].iloc[-1]))  # same bar in Cboe's SPX file
    urls = []
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world, cboe_vix=vix_new, cboe_spx=sp_new.iloc[-400:], log=urls))
    assert status["vix"]["source"] == "cboe" and data["vix"].iloc[-1] == 23.25
    assert status["sp500"]["source"] == "cboe" and "matches FRED SP500" in status["sp500"]["detail"]
    out = run.build(data, status, None, NOW, TODAY)
    su = out["sources_used"]
    assert su["vix"]["source"] == "cboe" and su["vix"]["data_asof"] == str(vix_new.index[-1].date()) > out["data_asof"]["VIXCLS"]
    assert su["sp500"]["source"] == "cboe"
    t4 = next(b for b in out["blocks"] if b["id"] == "T4")
    assert t4["today"]["vix"] == 23.25 and "cboe" in t4["today"]["data_source"]
    assert not any("stooq" in u or "yahoo" in u for u in urls)  # Stooq and Yahoo are off by default


def test_cboe_spx_that_disagrees_with_fred_is_rejected(tmp_path, world):
    bad = world["sp500"].iloc[-400:].copy()
    bad.iloc[-20:] += 1.0
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world, cboe_spx=bad))
    assert status["sp500"]["source"] == "fred-SP500" and "failed: cboe: disagrees with FRED SP500" in status["sp500"]["detail"]
    assert data["sp500"].iloc[-1] == world["sp500"].iloc[-1]


def test_cboe_history_never_overwrites_cached_long_history(tmp_path, world):
    cache = tmp_path / "cache"
    datamod.merge_cache("sp500", world["sp500"], cache)
    wrong = world["sp500"].iloc[-3000:].copy()
    wrong.iloc[:-60] *= 1.05                                           # wrong old closes in Cboe's file must be ignored
    data, _ = datamod.load_all(cache, make_fetch(world, cboe_spx=wrong))
    assert data["sp500"].iloc[-1000] == world["sp500"].iloc[-1000]


def test_vix_falls_back_to_fred_and_says_so(tmp_path, world):
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world))
    assert status["vix"]["source"] == "fred-VIXCLS" and "failed: cboe" in status["vix"]["detail"]
    out = run.build(data, status, None, NOW, TODAY)
    assert out["sources_used"]["sp500"]["source"] == "fred-SP500"
    assert out["sources_used"]["vix"]["data_asof"] == out["data_asof"]["VIXCLS"]


def test_yahoo_is_optional_and_last(tmp_path, world, monkeypatch):
    monkeypatch.setattr(datamod, "ENABLE_YAHOO", True)
    newer = _extend(world["VIXCLS"].iloc[-150:], 23.25)
    urls = []
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world, yahoo_vix=newer, log=urls))
    assert status["vix"]["source"] == "yahoo" and data["vix"].iloc[-1] == 23.25  # nothing higher in priority had the newer bar
    assert any("yahoo" in u for u in urls)


def test_hindsight_flags_in_blocks_and_summary(tmp_path, world):
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world))
    out = run.build(data, status, None, NOW, TODAY)
    by = {b["id"]: b for b in out["blocks"]}
    for i in ("T6", "T11"):
        assert "HINDSIGHT" in by[i]["method"] and by[i]["hindsight_note"]
    md = run.summary_md(out)
    assert md.count("HINDSIGHT FLAG") >= 3 and "Sources used" in md


# ---------------------------------------------------------------- same-day completeness
def _acquire(tmp_path, world, now, bar_after=None, fred_extra=None):
    """Run engine.acquire with a fake clock. bar_after = number of sleeps after which today's bar appears."""
    state = {"sleeps": 0}
    extended = _extend(world["sp500"], float(world["sp500"].iloc[-1]), 1) if bar_after is not None else None

    def fetch(url):
        if "id=SP500" in url and bar_after is not None and state["sleeps"] >= bar_after:
            return csv_for("SP500", extended.iloc[-2500:])
        return make_fetch(world)(url)

    def sleep(sec):
        assert sec == 20 * 60
        state["sleeps"] += 1

    data, status, tries = run.acquire(tmp_path / "cache", fetch=fetch, sleep=sleep, now_fn=lambda: now, log=lambda m: None)
    return data, status, tries, state["sleeps"]


def test_waits_nine_times_then_gives_up_on_a_trading_day(tmp_path, world):
    mon_after_close = datetime(2026, 12, 14, 21, 20, tzinfo=timezone.utc)   # Monday 16:20 New York; the bar for Dec 14 never arrives
    data, status, tries, sleeps = _acquire(tmp_path, world, mon_after_close)
    assert tries == 9 == sleeps
    out = run.build(data, status, None, mon_after_close, date(2026, 12, 14))
    assert any(s["reason"] == "sp500 not updated for today" for s in out["stale"])


def test_stops_waiting_as_soon_as_the_bar_arrives(tmp_path, world):
    mon_after_close = datetime(2026, 12, 14, 21, 20, tzinfo=timezone.utc)
    data, status, tries, sleeps = _acquire(tmp_path, world, mon_after_close, bar_after=2)
    assert tries == 2 == sleeps and data["sp500"].index[-1].date() == date(2026, 12, 14)


@pytest.mark.parametrize("now", [
    datetime(2026, 12, 13, 21, 20, tzinfo=timezone.utc),   # Sunday
    datetime(2026, 11, 26, 22, 0, tzinfo=timezone.utc),    # Thanksgiving
    datetime(2026, 7, 3, 21, 20, tzinfo=timezone.utc),     # Independence Day observed (Friday)
    datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc),    # Monday 10:00 New York: the day's bar cannot exist yet
])
def test_one_try_on_weekends_holidays_and_before_the_close(tmp_path, world, now):
    _, _, tries, sleeps = _acquire(tmp_path, world, now)
    assert tries == sleeps == 0


def test_nyse_holidays_2026():
    from engine.nyse import holidays, is_trading_day
    assert holidays(2026) == {date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
                              date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25)}
    assert is_trading_day(date(2026, 12, 14)) and not is_trading_day(date(2026, 12, 13)) and is_trading_day(date(2027, 12, 31))


def test_cboe_weekend_rows_are_dropped():
    text = cboe_spx_csv(synthetic_world()["sp500"].iloc[-300:]) + "12/06/2026,7297.070000\n"  # a Sunday
    s = datamod.parse_cboe_spx(text)
    assert pd.Timestamp("2026-12-06") not in s.index and (s.index.dayofweek < 5).all()
