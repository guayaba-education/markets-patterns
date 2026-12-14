"""T1, T2 and T11 must find exactly the planted episodes and dates."""
import numpy as np
import pandas as pd

from engine.common import months_between
from patterns import t01_drawdown, t02_retest, t11_lows
from tests.synth import LOWS_15, banded_series, planted_series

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
    assert td["analog_depth_band_pct"] == [10.0, 16.0]
    ub = out["unbanded"]["cases"]
    # F crashed to -14% (deeper than -12.5%) but regained its record in 10 days, so it never held its low for 14 days
    assert [c["peak_date"] for c in ub] == ["2000-12-29", "2002-06-28", "2004-01-30"]
    for c, low in zip(ub, ["2001-06-29", "2003-01-31", "2004-06-30"]):
        assert c["low_date"] == low
        i = s.index.get_loc(pd.Timestamp(low))
        assert c["date"] == s.index[i + HOLD].strftime("%Y-%m-%d")             # exactly 14 trading days after the low
        assert c["trading_days_since_low"] == HOLD
        assert s.iloc[i + 1:i + HOLD + 1].min() >= s.iloc[i]                    # no lower close in the holding period
        assert c["low_depth_pct"] <= -12.5
    # banded: A (-21%) and B (-18.2%) held lows are outside 10%..16%; only C (-12.6%) is inside
    assert [c["in_depth_band"] for c in ub] == [False, False, True]
    assert [c["peak_date"] for c in out["cases"]] == ["2004-01-30"]
    sec = out["secondary"]
    assert [c["peak_date"] for c in sec["cases"]] == ["2000-12-29", "2002-06-28", "2004-01-30", "2005-06-30"]
    assert all(c["drawdown_at_match_pct"] <= -12.5 for c in sec["cases"])
    assert [c["later_closed_1pct_below_low"] for c in ub] == [False, False, True]   # C undercuts its 229 low with 224
    assert [c["became_20pct_after_low"] for c in ub] == [False, False, False]       # A reached 21% but only down to the held low itself
    assert [c["became_20pct_bear"] for c in ub] == [True, False, False]              # episode-level (old) flag
    assert out["extra"]["episodes_10pct_since_1950"] == 4
    assert out["stats"]["label"] == "too few cases" and out["stats"]["hit_rate"] is None and out["stats"]["n"] == 1
    assert out["unbanded"]["stats"]["n"] == 3
    rk = td["bounce_rank_vs_analogs"]
    assert rk["of"] == 2 and rk["rank_from_weakest"] == 1 and rk["text"].startswith("weakest of 2")
    assert "Includes deeper first lows" in out["summary"] and "Before the bounce is known" in out["summary"]
    assert "HELD LOW" in out["method"] and "BANDED" in out["method"]


def test_t1_band_excludes_a_deep_first_held_low():
    s = banded_series()
    out = t01_drawdown.compute({"sp500": s})
    assert out["today"]["max_drawdown_current_episode_pct"] == -12.5 and out["today"]["analog_depth_band_pct"] == [10.0, 16.0]
    ub = {c["peak_date"]: c for c in out["unbanded"]["cases"]}
    assert sorted(ub) == ["2000-12-29", "2002-06-28", "2004-01-30"]                  # P, Q, R reach today's depth; S (-10.8%) does not
    assert ub["2000-12-29"]["low_depth_pct"] == -35.0 and ub["2000-12-29"]["in_depth_band"] is False
    assert ub["2002-06-28"]["low_depth_pct"] == -14.0 and ub["2002-06-28"]["in_depth_band"] is True
    assert ub["2004-01-30"]["low_depth_pct"] == -18.0 and ub["2004-01-30"]["in_depth_band"] is False
    assert [c["peak_date"] for c in out["cases"]] == ["2002-06-28"]                  # banded set: only Q
    assert out["stats"]["n"] == 1 and out["unbanded"]["stats"]["n"] == 3
    # P is already a 35% bear at its held low; the 20% share counts only declines after the held low, so P does not count
    assert ub["2000-12-29"]["became_20pct_bear"] is True and ub["2000-12-29"]["became_20pct_after_low"] is False
    assert out["unbanded"]["episode_reached_20pct_share"]["n"] == 3
    # the band is configurable: +/-6 points also admits R (-18%), +/-1 admits nothing
    assert [c["peak_date"] for c in t01_drawdown.compute({"sp500": s}, band=6)["cases"]] == ["2002-06-28", "2004-01-30"]
    assert t01_drawdown.compute({"sp500": s}, band=1)["cases"] == []


def test_t1_forward_returns_match_closes():
    s = planted_series()
    out = t01_drawdown.compute({"sp500": s})
    c0 = out["cases"][0]
    i = s.index.get_loc(pd.Timestamp(c0["date"]))
    assert c0["fwd_21d"] == round((s.iloc[i + 21] / s.iloc[i] - 1) * 100, 2)


def test_t1_a_longer_hold_removes_analogs_that_did_not_hold():
    s = planted_series()
    # days from each final low to the record being regained: A 177, B 127, C 106 (after its 224 retest low); F never holds 14
    peaks = lambda days: [c["peak_date"] for c in t01_drawdown.compute({"sp500": s}, days=days)["unbanded"]["cases"]]  # noqa: E731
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


def test_t2_held_low_variant():
    s = planted_series()
    out = t02_retest.compute({"sp500": s})
    v = out["held_low_variant"]
    assert v["hold_days"] == HOLD and v["differs_from_main"] is True
    # F regains its record 9 days after its low, before it can have held 14 days; C's case moves to day 14 after its low
    assert [c["peak_date"] for c in v["cases"]] == ["2002-06-28", "2004-01-30"]
    ic = s.index.get_loc(pd.Timestamp("2004-06-30"))
    assert v["cases"][1]["date"] == s.index[ic + HOLD].strftime("%Y-%m-%d")
    assert all(c["trading_days_since_low"] >= HOLD for c in v["cases"])
    assert "held 14 trading days" in out["summary"]
    # with no holding condition the variant equals the main set
    same = t02_retest.compute({"sp500": s}, hold=0)
    assert same["held_low_variant"]["differs_from_main"] is False and "does not change these numbers" in same["summary"]
