# Market pattern summary

S&P 500 data as of **2026-12-11**; generated 2026-12-13T20:55:20Z. Numbers only: historical frequencies, never advice. Returns are S&P 500 price returns in percent.

- **T1 Drawdown analogs: past declines that reached today's deepest drawdown** (n=21): The S&P is 9.6% below its record close; this decline already reached 11.6% (47 trading days since the high). From the date 21 past declines first reached 11.6%, the 63-day forward return was median +0.4% (mean +3.6%, hit rate 57%, n=21); 95% later closed at least 1% below that day's close and 52% became 20%+ bear markets.
  - HINDSIGHT FLAG: 'went_lower_1pct' and 'became_20pct_bear' describe what happened after each case date; they are not known on it.
- **T2 Retest after a correction low** (n=25): Today's bounce is 2.3% off the current low; after 25 past 10-20% corrections bounced that much, the low was undercut within 21 trading days 48% of the time and retested or undercut 60%; the lowest close in the next 21 days sat a median +0.0% from the low (negative = undercut).
- **T3 Fed hikes while the S&P was 10%+ below its high** (n=44): The S&P is 9.6% below its record; in 44 Fed-hike days since 1982 that fell during a 10%+ correction, the 63-day forward return was median +3.4% (mean +3.9%, hit rate 77%, n=44).
- **T4 VIX spike then calm: close above 35, then below 25 within 30 trading days** (n=19): VIX closed at 26.2 (86th percentile since 1990); in 20 past spikes above 35 that fell below 25 within 30 trading days, the S&P's 63-day forward return was median +7.7% (mean +4.7%, hit rate 79%, n=19).
- **T5 Seasonality: today's calendar date, and 17 December to year end** (n=76): For Dec 11, the S&P's next-10-trading-day return across 76 years was median +0.8% (mean +0.8%, hit rate 68%, n=76); 17 Dec to year end was median +1.1% (mean +1.1%, hit rate 75%, n=76).
- **T6 Midterm election cycle: the year after the last close before the election** (n=19): Since the 2026-11-02 close the S&P is -6.3% after 28 trading days (past midterms at the same point: median +2.5%, n=19); the full 252 days after the pre-election close returned median +15.1% (mean +15.6%, hit rate 100%, n=19).
  - HINDSIGHT FLAG: midterm-year lows (and the returns measured from them) are only known at year end; they cannot be identified in real time.
- **T7 Oil shocks: +50% in 6 months** (n=19): Brent is +4% over 6 months; in 19 past episodes of +50% oil, the S&P's 126-day forward return was median +2.9% (mean +0.7%, hit rate 63%, n=19), and a recession began within 12 months in 20% of cases not already in recession.
- **T8 Housing turns: real Case-Shiller falling year on year for 6+ months** (n=4): Real Case-Shiller is -2.1% year on year (negative streak: 16 months); after 5 past 6+ month negative streaks the S&P's 12-month forward return was too few cases (n=4; median +14.1%). 30-year mortgage 7.23% (+1.04 pp in 12 months, 50th percentile since 1971).
- **T9 Credit: high-yield spread level and 63-day widening** (n=1): High-yield spread is 3.76 pp (98th percentile since Dec 2023, only ~3 years available), +1.05 pp over 63 days; after 1 widening(s) of 150bp+ the S&P's 63-day return was too few cases (n=1; median +22.7%). Long-history proxy (Baa-10y, 100bp+ widenings since 1986): median +5.0% (mean +5.3%, hit rate 60%, n=5).
- **T10 Path analogs (similar shape, not a forecast; the spread of outcomes matters more than the average)** (n=10): Path analogs (similar shape, not a forecast; the spread of outcomes matters more than the average): the 10 closest non-overlapping 60-day shapes were followed by 63-day returns from -13.5% to +16.7% (median +5.4%); for 120-day shapes -8.1% to +27.8% (median +5.6%).
- **T11 Major-low spacing: lows ending declines of 15%+ (41-month cycle check)** (n=14): 15 lows ended 15%+ declines since 1950, a median 52 months apart (shortest 15, longest 118); the latest, 2025-04-08, was 20 months ago.
  - HINDSIGHT FLAG: each low is only identifiable after the index recovers; this describes history and is not a signal.
- **T12 Macro snapshot** (n=18): 18 macro series refreshed: 10y-2y +0.15 pp, payrolls 3-month average +47k, unemployment 4, 30y mortgage 7.23, VIX 26.23, HY spread 3.76.

Sources used: sp500: fred-SP500 through 2026-12-11 (failed first: yahoo: HTTPError: HTTP Error 429: Too Many Requests; yahoo-q2: HTTPError: HTTP Error 429: Too Many Requests); vix: fallback FRED VIXCLS through 2026-12-10 (Yahoo ^VIX failed: query2: HTTPError: HTTP Error 429: Too Many Requests)

## Stale / warnings

- sp500: sp500 not updated for today
