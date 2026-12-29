# Mini #40 - Documentation

SAMPLE data only (fictional Cedar Counter). Built 29 Dec 2026.
Local build; publishing is a separate step.

## Layout

- `src/generate_data.py` - deterministic SAMPLE generator (seed
  20261229): 1,096 daily rows planted additive
  (trend + weekly seasonal + N(0, 9,000) + six +65,000 Saturday
  promo outliers) and 60 monthly rows planted
  multiplicative (0.8%/month trend growth x seasonal factor x
  N(1, 0.015), two x1.09 outliers). Ground truth written to
  `data/raw/ground_truth_SAMPLE.csv`.
- `src/common.py` - paths, raw loaders, centred/trailing moving
  averages, classical decomposition (additive + multiplicative),
  hand-rolled ACF and Ljung-Box (regularised incomplete gamma for
  the chi-square p-value), error metrics, seasonal naive, SQLite
  scratch DB builder. The DB is a gitignored scratch artefact.
- `src/build.py` - regenerate everything (raw data, DB, lesson
  CSVs, charts, Excel workbook, guide MD/PDF, README,
  DOCUMENTATION, data README, cheatsheet, `outputs/summary.json`).
- `src/checks.py` - independent verification: raw CSVs and ground
  truth re-read; decomposition recomputed with plain Python loops
  (no numpy convolution, no shared code with build); reconstruction
  identity, index recovery vs planted, ACF/Ljung-Box recomputed by
  hand and cross-checked, forecast errors recomputed from the
  lesson CSVs, leakage/edge/model-choice traps recomputed, LICENSE
  identity, README/guide vs summary consistency, workbook readback,
  artefact presence. Exit 0 = pass.
- `docs/decomposition-cheatsheet.md` - one-page reference.

## Method notes

- Odd period (7): centred MA is the plain mean of the 7 centred
  points. Even period (12): 2x12 MA with half-weight ends, so the
  trend sits on a real month. Edges are NaN on purpose - a centred
  average does not exist there, and filling it with a trailing
  average is Lesson 10's edge trap, measured not hidden.
- Index normalisation: additive indices shifted to sum 0,
  multiplicative scaled to mean 1, before residuals are computed -
  otherwise seasonality steals level from trend.
- STL: statsmodels 0.15.0 `STL(period=7, robust=True)` for daily,
  `period=12` for monthly. Real STL, not a re-implementation;
  Lesson 08 compares its weekday-mean seasonal against classical
  and planted. Ljung-Box is hand-rolled and cross-checked against
  statsmodels `acorr_ljungbox` in both build and checks.
- Forecasts are train-only: decomposition, trend fit and indices
  never see the holdout (56 days / 12 months). Lesson 10's leaky
  variant deliberately breaks that rule to measure the flattery.

## Bugs found and fixed during the build (deep review)

1. **Monthly outliers stacked in June (first build).** Both x1.09
   outliers landed in June, inflating one index by construction and
   hiding the general fragility point. Moved to 2023-06 / 2025-09;
   September now honestly shows what 1 outlier in 4 observations
   does to a monthly index.
2. **Trailing-7 lag oversold (first build).** The guide claimed a
   clear centred-vs-trailing win at 7 days; measured MAE was a wash
   (noise hides a 3-day lag). Rewritten around the 28-day window
   where lag bias is material, with the 7-day wash stated plainly.
3. **Additive-vs-multiplicative diagnostic contradicted the text.**
   Additive residual CV fell between halves while the guide said it
   drifted up. Re-measured: PKR residual std grows, factor std is
   flat, CV alone acquits the wrong model - guide now teaches that
   caveat instead of hiding it.
4. **Ljung-Box rejection misread.** Classical residuals reject
   white noise hard (lag-1 ACF -0.21) even though planted noise is
   white; first draft called this "small". Added the planted-noise
   control (p ~0.85) and reframed Lesson 06 around filter-induced
   autocorrelation.
5. **checks.py chi-square helper assumed even dof** and crashed on
   Ljung-Box lag 7; fixed with an erfc recurrence for odd dof,
   still independent of common.py's incomplete gamma. A monthly
   reconstruction tolerance also sat 0.002 inside the rounding
   bound and failed a correct row; widened with the reason stated.

## Data model

Two raw tables (`daily_revenue_SAMPLE.csv`,
`monthly_revenue_SAMPLE.csv`) plus `ground_truth_SAMPLE.csv`
(planted trend/seasonal/noise/outlier per period, both series).
SQLite scratch DB mirrors raw + classical components
(`daily_revenue`, `monthly_revenue` tables); rebuilt by build.py,
never uploaded. Money is fictional SAMPLE PKR, daily rounded to
nearest 10, monthly to nearest 100 - so reconstruction identities
hold to rounding, and checks use tolerances that say so.
