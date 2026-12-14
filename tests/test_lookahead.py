"""Truncating the data at a past date must not change cases that lie before that date."""
import pandas as pd
import pytest

from patterns import t01_drawdown, t02_retest, t04_vix, t07_oil, t09_credit
from tests.synth import synthetic_world

CUTOFF = pd.Timestamp("2005-06-30")
MARGIN = pd.Timedelta(days=400)  # forward windows of the older cases are complete before the cutoff


def trunc(D, cutoff):
    return {k: v[v.index <= cutoff] if hasattr(v, "index") else v for k, v in D.items()}


def fwd_fields(case):
    return {k: v for k, v in case.items() if k.startswith(("fwd_", "min_vs_low_", "undercut_", "retest_")) or k in ("date", "sp500_date")}


def check(mod, kwargs=None, min_cases=1):
    kwargs = kwargs or {}
    D = synthetic_world()
    full = mod.compute(D, **kwargs)["cases"]
    part = mod.compute(trunc(D, CUTOFF), **kwargs)["cases"]
    old = lambda cs: {c["date"]: fwd_fields(c) for c in cs if pd.Timestamp(c["date"]) <= CUTOFF - MARGIN}  # noqa: E731
    a, b = old(full), old(part)
    assert len(a) >= min_cases, "synthetic data produced too few cases to test anything"
    assert a == b


def test_t1():
    check(t01_drawdown, {"depth": -12.0, "days": 14}, min_cases=3)


def test_t2():
    check(t02_retest, {"bounce": 0.03}, min_cases=3)


def test_t4():
    check(t04_vix, min_cases=1)


def test_t7():
    check(t07_oil, min_cases=1)


def test_t9():
    D = synthetic_world()
    # the spread series is short (2023+) so test the shared widening routine on the long Baa series
    full, _ = t09_credit._cases(D["sp500"], D["BAA10Y"], 0.5, "x")
    part, _ = t09_credit._cases(D["sp500"][D["sp500"].index <= CUTOFF], D["BAA10Y"][D["BAA10Y"].index <= CUTOFF], 0.5, "x")
    old = lambda cs: {c["date"]: fwd_fields(c) for c in cs if pd.Timestamp(c["date"]) <= CUTOFF - MARGIN}  # noqa: E731
    assert len(old(full)) >= 1 and old(full) == old(part)


def test_t1_sees_no_future_data_when_future_is_scrambled():
    D = synthetic_world()
    s = D["sp500"].copy()
    a = t01_drawdown.compute({"sp500": s}, depth=-12.0, days=14)["cases"]
    s2 = s.copy()
    s2[s2.index > CUTOFF] = s2[s2.index > CUTOFF].to_numpy()[::-1]  # scramble everything after the cutoff
    b = t01_drawdown.compute({"sp500": s2}, depth=-12.0, days=14)["cases"]
    pick = lambda cs: [(c["date"], c["low_depth_pct"], c["bounce_from_low_pct"]) for c in cs if pd.Timestamp(c["date"]) <= CUTOFF - MARGIN]  # noqa: E731
    assert pick(a) == pick(b) and len(pick(a)) >= 3
