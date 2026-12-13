"""T1, T2 and T11 must find exactly the planted episodes and dates."""
import numpy as np
import pandas as pd

from patterns import t01_drawdown, t02_retest, t11_lows
from tests.synth import LOWS_15, planted_series


def first_date(s, cond):
    return s.index[np.flatnonzero(cond.to_numpy())[0]].strftime("%Y-%m-%d")


def test_t1_finds_the_three_planted_declines():
    s = planted_series()
    out = t01_drawdown.compute({"sp500": s})
    assert out["today"]["drawdown_pct"] == -12.0
    assert out["today"]["record_date"] == "2006-01-31"
    cases = out["cases"]
    assert [c["peak_date"] for c in cases] == ["2000-12-29", "2002-06-28", "2004-01-30"]
    # independent expectation: first close at least 11% below the record (within 1 point of -12%)
    peaks = {"2000-12-29": 200.0, "2002-06-28": 220.0, "2004-01-30": 262.0}
    for c in cases:
        pk = pd.Timestamp(c["peak_date"])
        seg = s[s.index >= pk]
        exp = first_date(seg, seg <= peaks[c["peak_date"]] * 0.89)
        assert c["date"] == exp
    assert [c["episode_max_drawdown_pct"] for c in cases] == [-21.0, -18.18, -14.5]  # C ends at the 224 retest low
    assert out["extra"]["episodes_10pct_since_1950"] == 3
    assert out["extra"]["bear_20pct_share"]["n"] == 3 and out["extra"]["bear_20pct_share"]["share"] is None  # n<5 -> no share
    assert [c["became_20pct_bear"] for c in cases] == [True, False, False]
    assert all(c["lower_low_after"] for c in cases)
    assert out["stats"]["label"] == "too few cases" and out["stats"]["hit_rate"] is None


def test_t1_forward_returns_match_closes():
    s = planted_series()
    out = t01_drawdown.compute({"sp500": s})
    c0 = out["cases"][0]
    i = s.index.get_loc(pd.Timestamp(c0["date"]))
    assert c0["fwd_21d"] == round((s.iloc[i + 21] / s.iloc[i] - 1) * 100, 2)


def test_t2_finds_B_and_C_not_A_not_the_dip():
    s = planted_series()
    out = t02_retest.compute({"sp500": s})
    assert out["today"]["bounce_used_pct"] == 1.0
    cases = out["cases"]
    assert [c["peak_date"] for c in cases] == ["2002-06-28", "2004-01-30"]  # A is past 20% by the time it bounces; D is only 5%
    for c, low_date, low in zip(cases, ["2003-01-31", "2004-06-30"], [180.0, 229.0]):
        assert c["low_date"] == low_date
        seg = s[s.index > pd.Timestamp(low_date)]
        assert c["date"] == first_date(seg, seg >= low * 1.01)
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
