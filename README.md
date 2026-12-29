# Mini #40 - Python Time-Series Decomposition & Seasonality Pack

**SAMPLE / DEMO data only.** I invented Cedar Counter (a fictional
grocery store, name checked unused across my earlier projects) for
this pack. I never claim this as real client work. The series are
planted with known trend, seasonality and noise, so every recovered
component is scored against ground truth - the checks prove the
methods recover what was put in, not just that the code runs.

**Why I built this pack:** "sales are up" means nothing until you
know how much is trend, how much is Saturday, and how much is noise.
Decomposition is where that answer comes from - and where three
quiet traps live: seasonal indices estimated on the full series
leaking into backtests, centred averages that do not exist at the
edges (exactly where decisions happen), and additive models fitted
to multiplicative worlds.

## Business question

"Given 1,096 days of daily revenue
(2024-01-01 to 2026-12-31) and
60 months of monthly revenue
(2022-01 to 2026-12) for one
fictional store, can classical decomposition, STL and a
decomposition forecast recover the planted weekly/monthly
seasonality, leave clean residuals, and beat a seasonal-naive
baseline out of sample - with every number verified against the
planted truth?"

## Headline numbers (verified, SAMPLE data)

| Measure | Value |
|---|---|
| Daily series | 1,096 days, total PKR 553,413,100, mean PKR 504,939/day |
| Monthly series | 60 months, total PKR 884,260,200 |
| Weekly seasonal index recovery | worst error PKR 3,123 (Saturday planted +62,000, recovered 65,123) |
| Monthly seasonal factor recovery | worst error 0.0284 (December planted 1.151, recovered 1.138) |
| Daily residual std | PKR 9,156 (8,399 without the 6 planted promo outliers; planted noise sigma 9,000) |
| Centred vs trailing trend | 28-day MAE vs planted trend PKR 1,588 centred vs 2,080 trailing (trailing bias PKR -1,769); at 7 days noise hides the lag |
| Variance explained | seasonality 28.5%, trend+seasonality 97.8% of daily variance |
| Residual ACF / Ljung-Box | daily lag-1 ACF -0.212, LB lag-14 rejects - but planted noise is white (p 0.85): the centred-MA filter manufactures the autocorrelation |
| STL vs classical (Saturday index error) | STL PKR 1,984 vs classical PKR 3,123 - robust weights resist the promo Saturdays |
| 56-day forecast MAPE | decomposition 1.07% vs seasonal naive 1.43% |
| 12-month forecast MAPE | decomposition 1.56% vs seasonal naive 9.07% |
| Leakage trap | full-series indices flatter backtest MAPE by 0.008 points (1.347% leaky vs 1.355% honest, 12 origins) |
| Edge effects | centred trend missing 6 daily / 12 monthly points; trailing substitute errs PKR -1,605 on the last day |

## The 10 lessons

Each lesson writes `outputs/<lesson>.csv`; `src/checks.py`
recomputes every output independently (pure-Python loops, no shared
decomposition code) and scores recovered components against the
planted ground truth in `data/raw/ground_truth_SAMPLE.csv`.

1. **Classical additive decomposition** - 2x7-style centred MA (odd period), detrended weekday means, indices normalised to sum 0 (1,096 rows out).
2. **Multiplicative decomposition** - 2x12 centred MA, ratio-to-trend month means, indices mean 1 (60 rows out).
3. **Centred moving-average trend** - Trailing vs centred 7/28-day MA scored against planted trend (1,096 rows out).
4. **Seasonal indices (weekly + monthly)** - Index recovery error in PKR / factor points (19 rows out).
5. **Detrending & deseasonalising** - Variance reduction; weekday-mean range before/after (1,096 rows out).
6. **Residual diagnostics** - Hand-rolled ACF + Ljung-Box, cross-checked vs statsmodels (28 rows out).
7. **Seasonal-naive baseline** - Holdout MAE/RMSE/MAPE: seasonal naive vs naive vs mean (68 rows out).
8. **STL robust decomposition** - statsmodels STL (robust) vs classical, vs planted truth (1,096 rows out).
9. **Decomposition-based forecast** - 56-day and 12-month holdout forecasts, honest errors (68 rows out).
10. **Common traps** - Each trap measured in PKR / MAPE points, not just described (15 rows out).

## How to run

```bash
pip install -r requirements.txt
python3 src/build.py    # regenerate data + DB + outputs + guide + summary.json
python3 src/checks.py   # independent verification (exit 0 = pass)
```

Classical decomposition, ACF and Ljung-Box are hand-rolled in
`src/common.py` (numpy only) so the maths is visible. statsmodels is
used for real STL robust decomposition (Lesson 08) and to
cross-check the hand-rolled Ljung-Box p-values (Lesson 06) - stated
plainly, not hidden. The SQLite database
(`data/cedar_counter_SAMPLE.db`) is a rebuildable scratch artefact
and is not uploaded.

## Outputs

`outputs/` holds per-lesson CSVs, three charts (daily decomposition
panels, seasonal indices + residual ACF, holdout forecast), an Excel
workbook (`decomposition_workbook.xlsx`: summary, lessons, seasonal
indices, diagnostics, forecast, traps), the guide
(`decomposition_guide.md` + PDF) and `summary.json` - every number
above comes from that file and is checked against this README by
`src/checks.py`. `docs/decomposition-cheatsheet.md` is the one-page
reference.

## Honest limits

- Planted structure is clean by design (fixed seasonal indices,
  smooth trend, iid noise, six labelled outliers). Recovery errors
  here are a floor: real retail series have evolving seasonality,
  Eid/Ramadan calendar effects, month-length effects, price/promo
  drivers and autocorrelated noise.
- Classical decomposition assumes seasonality never changes and
  leaves the trend undefined at both edges; STL relaxes both but
  its edge trend revises as new data arrives.
- The decomposition forecast extrapolates the recent deseasonalised
  trend blindly - no promotions, prices, stock or competitor
  information. It beats seasonal naive here because the planted
  trend is real; on a trendless series the gap would vanish.
- Classical residuals are not white even when the true noise is:
  the centred-MA trend induces negative lag-1 autocorrelation
  (measured lag-1 ACF -0.212 against planted-white
  noise). Ljung-Box on decomposition residuals diagnoses the
  filter as much as the data.
