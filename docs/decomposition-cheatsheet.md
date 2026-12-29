# Decomposition & seasonality cheat sheet (Mini #40, SAMPLE)

## The two models

| | Additive | Multiplicative |
|---|---|---|
| Form | y = trend + seasonal + residual | y = trend x seasonal x residual |
| Seasonal index | PKR amount, sums to 0 over a cycle | factor, mean 1 over a cycle |
| Use when | seasonal swing is a fixed amount | swing scales with level |
| Detrended | y - trend | y / trend |
| Deseasonalised | y - seasonal | y / seasonal |
| Diagnostic | residual spread stable in PKR across halves | residual factor spread stable across halves |

## Classical decomposition in 5 steps

1. Trend = centred moving average (period = seasonal cycle).
   Odd period: plain centred mean. Even period: 2 x period MA
   (half-weight ends) so the trend lands on a real time point.
2. Detrend: subtract (additive) or divide (multiplicative).
3. Seasonal index per phase = mean detrended value for that phase.
4. Normalise: additive indices sum to 0; multiplicative mean 1.
5. Residual = what is left. Reconstruction is exact wherever the
   centred trend exists - if yours is not, a step is wrong.

## Rules that save you

- **Edges are missing, honestly.** Centred MA loses half a cycle at
  each end (3 days for weekly, 6 months for monthly). Substituting
  a trailing average at "today" imports lag bias exactly where the
  decision is. STL estimates edges, but they revise.
- **Centred = future data.** Right for analysis, leakage for live
  signals and backtests.
- **Re-estimate inside every backtest fold.** Indices from the full
  series have seen the holdout; the flattery is small on long
  stable series and decisive on short or shifting ones.
- **Beat seasonal naive first.** Repeat-last-cycle is the baseline;
  a model that cannot beat it out of sample adds cost, not signal.
- **Check residuals, not just fit.** ACF spikes at the seasonal lag
  = seasonality left behind; Ljung-Box summarises it. Fat tails =
  outliers/promotions - consider robust STL before trusting
  classical indices (one promo Saturday inflates every Saturday).
- **Deseasonalise before comparing, detrend before indexing.**
  Wrong order contaminates both components.
- **Normalisation is not cosmetic.** Un-normalised indices steal
  level from the trend and bias every forecast built on them.
