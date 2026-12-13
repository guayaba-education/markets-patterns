"""T1, T2 and T11 must find exactly the planted episodes and dates."""
import numpy as np
import pandas as pd

from patterns import t01_drawdown, t02_retest, t11_lows
from tests.synth import LOWS_15, planted_series


def first_date(s, cond):
    return s.index[np.flatnonzero(cond.to_numpy())[0]].strftime("%Y-%m-%d")


def test_t1_matches_on_the_deepest_point_not_on_the_bounce():
    s = planted_series()
    out = t01_drawdown.compute({"sp500": s})
    td = out["today"]
    assert td["drawdown_pct"] == round((282 / 310 - 1) * 100, 2) == -9.03          # today, after the bounce
    assert td["max_drawdown_current_episode_pct"] == round((272 / 310 - 1) * 100, 2) == -12.26  # deepest point so far
    assert td["max_drawdown_date"] == "2006-05-31" and td["record_date"] == "2006-01-31"
    cases = out["cases"]
    assert [c["peak_date"] for c in cases] == ["2000-12-29", "2002-06-28", "2004-01-30"]
    deepest = 272 / 310 - 1
    peaks = {"2000-12-29": 200.0, "2002-06-28": 220.0, "2004-01-30": 262.0}
    for c in cases:
        pk = pd.Timestamp(c["peak_date"])
        seg = s[s.index >= pk]
        dd = seg / peaks[c["peak_date"]] - 1
        assert c["date"] == first_date(seg, dd <= deepest)                 # first close at the 12.26% depth
        assert c["drawdown_at_match_pct"] <= -12.26 and c["drawdown_at_match_pct"] > -13.5
        # matching on today's 9.03% instead would have picked an earlier date
        assert first_date(seg, dd <= -0.0903) < c["date"]
    assert [c["episode_max_drawdown_pct"] for c in cases] == [-21.0, -18.18, -14.5]  # C ends at the 224 retest low
    assert out["extra"]["episodes_10pct_since_1950"] == 3
    assert out["extra"]["bear_20pct_share"]["n"] == 3 and out["extra"]["bear_20pct_share"]["share"] is None  # n<5 -> no share
    assert [c["became_20pct_bear"] for c in cases] == [True, False, False]
    for c in cases:  # independent check of the "went lower" flag: a close 1%+ under the case-date close before the record is regained
        i = s.index.get_loc(pd.Timestamp(c["date"]))
        pk = peaks[c["peak_date"]]
        after = s.iloc[i + 1:]
        after = after[: np.flatnonzero((after > pk).to_numpy())[0]] if (after > pk).any() else after
        assert c["went_lower_1pct"] == bool((after <= s.iloc[i] * 0.99).any()) is True
    assert out["stats"]["label"] == "too few cases" and out["stats"]["hit_rate"] is None
    assert "reached" in out["summary"] and "12.3%" in out["summary"]


def test_t1_forward_returns_match_closes():
    s = planted_series()
    out = t01_drawdown.compute({"sp500": s})
    c0 = out["cases"][0]
    i = s.index.get_loc(pd.Timestamp(c0["date"]))
    assert c0["fwd_21d"] == round((s.iloc[i + 21] / s.iloc[i] - 1) * 100, 2)


def test_t1_hindsight_note_when_episode_is_shallow():
    s = planted_series()
    out = t01_drawdown.compute({"sp500": s}, depth=-6.0)
    assert "HINDSIGHT" in out["method"] and out["today"]["note"]


def test_t2_finds_B_and_C_not_A_not_the_dip():
    s = planted_series()
    out = t02_retest.compute({"sp500": s})
    x = 282 / 272 - 1  # today's bounce off the episode low
    assert out["today"]["bounce_used_pct"] == round(x * 100, 2)
    cases = out["cases"]
    assert [c["peak_date"] for c in cases] == ["2002-06-28", "2004-01-30"]  # A is past 20% by the time it bounces; D is only 5%
    for c, low_date, low in zip(cases, ["2003-01-31", "2004-06-30"], [180.0, 229.0]):
        assert c["low_date"] == low_date
        seg = s[s.index > pd.Timestamp(low_date)]
        assert c["date"] == first_date(seg, seg >= low * (1 + x))
    b, c = cases
    assert not b["undercut_63d"] and not b["retest_21d"]
    assert c["undercut_63d"] is True and not c["undercut_21d"]
    assert c["min_vs_low_63d_pct"] == round((224.0 / 229.0 - 1) * 100, 2)


def test_t11_finds_planted_lows_and_spacing():
    s = planted_series()
    out = t11_lows.compute({"sp500": s})
    lows = [c["date"] for c in out["cases"] if not c["provisional"]]
    assert lows == LOWS_15
    assert out["cases"][1]["months_since_previous_low"] == round((pd.Timestamp("2003-01-31") - pd.Timestamp("2001-06-29")).days / 30.4375, 1)
    assert out["today"]["latest_confirmed_low"] == "2003-01-31"
    assert abs(out["today"]["months_since_latest_confirmed_low"] - 41.0) < 0.3
