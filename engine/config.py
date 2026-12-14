"""Tunable settings for the pattern tests (everything else is fixed by the definitions in the README)."""

# T1: an analog is kept only if the depth of its first held low is within today's deepest drawdown +/- this many
# percentage points (and at least 10%). Today 11.6% -> 8.1% to 15.1%, then floored at 10%.
T1_DEPTH_BAND_POINTS = 3.5
T1_MIN_DEPTH_PCT = 10.0
