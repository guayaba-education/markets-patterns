# markets-patterns

A free, nightly **pattern engine** for the Markets project. It downloads public market and housing data, runs fixed
historical pattern tests, and commits the results as JSON. It computes and publishes numbers only. It never gives advice.

- `out/patterns.json`: all results (stable shape, read by the dashboard task)
- `out/SUMMARY.md`: one readable line per block
- `out/history/YYYY-MM-DD.json`: dated copy (date = last S&P 500 bar in the data)
- `data/cache/`: every raw download, committed, so history survives a source outage

Run locally (one command):

```bash
pip install -r requirements.txt && python -m engine.run
```

`python -m engine.run --no-fetch` computes from the cache only. `python -m pytest -q` runs the tests.

## Rules every number follows

- Every statistic carries its sample: `n`, the `dates` it is based on, `hit_rate`, `median`, `mean`, `best`, `worst`. With n < 5 the stat is labeled "too few cases" and has no hit rate.
- No lookahead: a case is chosen using only data available on its date (tested). Columns that describe an outcome known only later are marked as such.
- S&P 500 means the price index (no dividends). Returns are in percent.
- If a download fails, the affected blocks keep yesterday's output and are listed in `stale` with the reason. The run never fails because of one source.
- If the S&P's latest bar is not today's date (New York), `stale` contains "sp500 not updated for today" (weekend, holiday, data not posted).

## Tests (patterns/)

| id | what it measures |
|----|------------------|
| T1 | Drawdown analogs: past 10%+ declines at today's depth; forward 5/21/63/126/252-day returns; shares that made a lower low / became 20%+ bears |
| T2 | Retest after a correction low: after a bounce as big as today's, how often a 10-20% correction's low was retested or undercut within 10/21/63 days |
| T3 | Fed hikes while the S&P was 10%+ below its high; forward 5/21/63/252 days |
| T4 | VIX above 35, then below 25 within 30 trading days; forward returns; today's VIX percentile since 1990 |
| T5 | Seasonality: next 10 trading days from today's calendar date since 1950, and 17 Dec to year end |
| T6 | Midterm cycle: 252-day return from the last close before each midterm election and from each midterm-year low; where the current cycle stands |
| T7 | Oil up 50%+ in 6 months: forward 63/126/252 days and whether an NBER recession followed within 12 months |
| T8 | Real Case-Shiller falling year on year for 6+ months: forward 12/24-month returns and max drawdown; current streak; 30-year mortgage change and percentile |
| T9 | High-yield spread level, percentile, 63-day change, and S&P returns after 150bp+ widenings |
| T10 | Path analogs: closest non-overlapping 60 and 120-day shapes since 1950 and the spread of what followed (similar shape, not a forecast) |
| T11 | Lows that ended 15%+ declines, months between them, months since the latest (41-month cycle check) |
| T12 | Macro snapshot: latest, 1-year change and percentile for each FRED series, 10y-2y spread, 3-month average payroll change |

## Data sources (no keys)

- **S&P 500 daily, 1950 on**: tried in this order, merged into `data/cache/sp500.csv` (new values win, old rows kept): Stooq CSV, Yahoo Finance chart API (`^GSPC`), FRED `SP500` (about 10 years; only appends recent days onto the cached history).
- **FRED** keyless CSV (`fredgraph.csv?id=`): VIXCLS, DGS10, DGS2, BAMLH0A0HYM2, DFEDTARU + DFEDTAR (stitched), DCOILBRENTEU, DCOILWTICO, MORTGAGE30US, CSUSHPINSA, CPIAUCSL, UNRATE, PAYEMS, ICSA, HOUST, MSACSR. Added: WTISPLC (monthly WTI to 1946) and BAA10Y (Baa minus 10y, to 1986).
- NBER recession dates are a hard-coded table in `patterns/t07_oil.py`.

## Known limits

- No implied volatility and no per-stock breadth data: neither is free. Kramer-style volatility breadth stays a published stat on the dashboard.
- Stooq now serves a JavaScript bot challenge, so scripts cannot read it; Yahoo is the working long-history source.
- FRED serves only about 3 years of the ICE BofA high-yield spread. "Percentile since 1997" is therefore impossible; T9 reports the percentile over what is cached and adds a Baa-10y proxy back to 1986. The cache keeps growing from the first run.
- The Fed target series (DFEDTAR) starts in 1982, so T3 cannot cover earlier cycles. Oil before 1986 uses monthly averages.
- Hindsight-defined items are labeled: midterm-year lows (T6), "lower low / bear" flags (T1), and major lows (T11).
- Past frequencies are descriptions, not forecasts. Many cases overlap in time, so effective sample sizes are smaller than n.
