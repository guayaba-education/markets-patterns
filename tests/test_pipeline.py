"""Schema, stale handling and fallbacks, run through the real engine on synthetic data."""
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from engine import data as datamod
from engine import run
from tests.synth import csv_for, synthetic_world, yahoo_json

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


def make_fetch(world, fail=(), yahoo_vix=None, log=None):
    def fetch(url):
        if log is not None:
            log.append(url)
        if "yahoo" in url and "%5EVIX" in url and yahoo_vix is not None:
            return yahoo_json(yahoo_vix)
        if "fredgraph" in url:
            sid = url.split("id=")[1]
            if sid in fail:
                raise RuntimeError("simulated outage")
            if sid == "SP500":
                return csv_for("SP500", world["sp500"].iloc[-2500:])
            return csv_for(sid, world[sid])
        raise RuntimeError("blocked")  # Stooq and Yahoo are down in these tests -> FRED SP500 fallback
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


def test_vix_prefers_yahoo_and_records_source_and_date(tmp_path, world):
    import pandas as pd
    v = world["VIXCLS"]
    newer = pd.concat([v.iloc[-150:], pd.Series([23.25], index=[v.index[-1] + pd.offsets.BDay(1)])])
    urls = []
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world, yahoo_vix=newer, log=urls))
    assert status["vix"]["source"] == "yahoo" and data["vix"].iloc[-1] == 23.25
    out = run.build(data, status, None, NOW, TODAY)
    su = out["sources_used"]["vix"]
    assert su["source"] == "yahoo" and su["data_asof"] == out["data_asof"]["vix"] > out["data_asof"]["VIXCLS"]
    assert "Yahoo ^VIX through" in su["detail"]
    t4 = next(b for b in out["blocks"] if b["id"] == "T4")
    assert t4["today"]["vix"] == 23.25
    assert not any("stooq" in u for u in urls)  # Stooq is off by default


def test_vix_falls_back_to_fred_and_says_so(tmp_path, world):
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world))
    assert status["vix"]["source"] == "fred" and "fallback FRED VIXCLS" in status["vix"]["detail"]
    out = run.build(data, status, None, NOW, TODAY)
    assert out["sources_used"]["sp500"]["source"] == "fred-SP500"
    assert "fallback" in out["sources_used"]["vix"]["detail"]


def test_hindsight_flags_in_blocks_and_summary(tmp_path, world):
    data, status = datamod.load_all(tmp_path / "cache", make_fetch(world))
    out = run.build(data, status, None, NOW, TODAY)
    by = {b["id"]: b for b in out["blocks"]}
    for i in ("T6", "T11"):
        assert "HINDSIGHT" in by[i]["method"] and by[i]["hindsight_note"]
    md = run.summary_md(out)
    assert md.count("HINDSIGHT FLAG") >= 3 and "Sources used" in md
