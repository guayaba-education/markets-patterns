"""T1, T2 and T11 must find exactly the planted episodes and dates."""
import numpy as np
import pandas as pd

from engine.common import months_between
from patterns import t01_drawdown, t02_retest, t11_lows
from tests.synth import LOWS_15, planted_series

HOLD = 14  # trading days between today's low (2006-05-31) and today (2006-06-20) in the planted series


def first_date(s, cond):
    return s.index[np.flatnonzero(cond.to_numpy())[0]].strftime("%Y-%m-%d")


def test_t1_conditions_on_depth_and_days_since_low():
    s = planted_series()
    out = t01_drawdown.compute({"sp500": s})
    td = out["today"]
    assert td["drawdown_pct"] == round((290 / 320 - 1) * 100, 2)                # today, after the bounce
    assert td["max_drawdown_current_episode_pct"] == -12.5 and td["low_date"] == "2006-05-31"
    assert td["trading_days_since_low_without_lower_close"] == HOLD
    assert td["bounce_from_low_pct"] == round((290 / 280 - 1) * 100, 2)
    cases = out["cases"]
    # F crashed to -14% (deeper than -12.5%) but regained its record in 10 days, so it never held its low for 14 days
    assert [c["peak_date"] for c in cases] == ["2000-12-29", "2002-06-28", "2004-01-30"]
    for c, low in zip(cases, ["2001-06-29", "2003-01-31", "2004-06-30"]):
        assert c["low_date"] == low
        i = s.index.get_loc(pd.Timestamp(low))
        assert c["date"] == s.index[i + HOLD].strftime("%Y-%m-%d")             # exactly 14 trading days after the low
        assert c["trading_days_since_low"] == HOLD
        assert s.iloc[i + 1:i + HOLD + 1].min() >= s.iloc[i]                    # no lower close in the holding period
        assert c["low_depth_pct"] <= -12.5
    # every case has the property; nothing is a case for the 14-day hold unless it has it
    sec = out["secondary"]
    assert [c["peak_date"] for c in sec["cases"]] == ["2000-12-29", "2002-06-28", "2004-01-30", "2005-06-30"]
    assert "2005-06-30" not in [c["peak_date"] for c in cases]
    # older view: first close at the -12.5% depth, which is earlier than the held-low date for every episode
    for p, c in zip(sec["cases"], [*cases, None]):
        if c:
            assert p["date"] < c["date"]
    assert all(c["drawdown_at_match_pct"] <= -12.5 for c in sec["cases"])
    # "later closed 1% below the low": C undercuts its 229 low with 224; A and B never do
    assert [c["later_closed_1pct_below_low"] for c in cases] == [False, False, True]
    assert [c["became_20pct_bear"] for c in cases] == [True, False, False]
    assert out["extra"]["episodes_10pct_since_1950"] == 4
    assert out["extra"]["bear_20pct_share"] == {"n": 3, "share": None, "label": "too few cases"}
    assert out["stats"]["label"] == "too few cases" and out["stats"]["hit_rate"] is None
    # rank of today's bounce against the analogs' bounce on their case dates
    rk = td["bounce_rank_vs_analogs"]
    past = [c["bounce_from_low_pct"] for c in cases]
    assert rk["of"] == 4 and rk["rank_from_weakest"] == 1 + sum(v < td["bounce_from_low_pct"] for v in past) == 3
    assert rk["text"].startswith("3rd weakest of 4")
    assert "held their low 14 days" in out["summary"] and "Before the bounce is known" in out["summary"]


def test_t1_forward_returns_match_closes():
    s = planted_series()
    out = t01_drawdown.compute({"sp500": s})
    c0 = out["cases"][0]
    i = s.index.get_loc(pd.Timestamp(c0["date"]))
    assert c0["fwd_21d"] == round((s.iloc[i + 21] / s.iloc[i] - 1) * 100, 2)


def test_t1_a_longer_hold_removes_analogs_that_did_not_hold():
    s = planted_series()
    # days from each final low to the record being regained: A 177, B 127, C 106 (after its 224 retest low); F never holds 14
    peaks = lambda days: [c["peak_date"] for c in t01_drawdown.compute({"sp500": s}, days=days)["cases"]]  # noqa: E731
    assert peaks(100) == ["2000-12-29", "2002-06-28", "2004-01-30"]
    assert peaks(150) == ["2000-12-29"]
    assert peaks(300) == []


def test_t1_hindsight_note_when_episode_is_shallow():
    out = t01_drawdown.compute({"sp500": planted_series()}, depth=-6.0)
    assert "HINDSIGHT" in out["method"] and out["today"]["note"]


def test_t2_finds_B_C_F_not_A_not_the_dip():
    s = planted_series()
    out = t02_retest.compute({"sp500": s})
    x = 290 / 280 - 1  # today's bounce off the episode low
    assert out["today"]["bounce_used_pct"] == round(x * 100, 2)
    cases = out["cases"]
    assert [c["peak_date"] for c in cases] == ["2002-06-28", "2004-01-30", "2005-06-30"]  # A is past 20% by the time it bounces; D is only 5%
    for c, low_date, low in zip(cases, ["2003-01-31", "2004-06-30", "2005-07-14"], [180.0, 229.0, 258.0]):
        assert c["low_date"] == low_date
        seg = s[s.index > pd.Timestamp(low_date)]
        assert c["date"] == first_date(seg, seg >= low * (1 + x))
    b, c, f = cases
    assert not b["undercut_63d"] and not b["retest_21d"] and not f["undercut_63d"]
    assert c["undercut_63d"] is True and not c["undercut_21d"]
    assert c["min_vs_low_63d_pct"] == round((224.0 / 229.0 - 1) * 100, 2)


def test_t11_finds_planted_lows_and_spacing():
    s = planted_series()
    out = t11_lows.compute({"sp500": s})
    lows = [c["date"] for c in out["cases"] if not c["provisional"]]
    assert lows == LOWS_15  # F (-14%) and E (-12.5%) are not 15% declines
    assert out["cases"][1]["months_since_previous_low"] == round((pd.Timestamp("2003-01-31") - pd.Timestamp("2001-06-29")).days / 30.4375, 1)
    assert out["today"]["latest_confirmed_low"] == "2003-01-31"
    assert out["today"]["months_since_latest_confirmed_low"] == months_between("2003-01-31", s.index[-1])
