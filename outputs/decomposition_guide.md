# Time-series decomposition & seasonality guide (Mini #40, SAMPLE)

Cedar Counter is fictional; every number below is SAMPLE data with
planted ground truth, so each method is scored against what was
actually put into the series - not against how plausible it looks.

## The two series

- Daily revenue 2024-01-01 to 2026-12-31
  (1,096 days), planted ADDITIVE: trend + weekly
  seasonal (Saturday +62,000 PKR, Monday -38,000) + noise
  (sigma 9,000) + six Saturday promo outliers (+65,000).
- Monthly revenue 2022-01 to 2026-12
  (60 months), planted MULTIPLICATIVE: trend growing
  0.8%/month x seasonal factor (December peak) x noise (1.5%).

## Lesson 01 - classical additive decomposition

Trend = centred 7-day moving average; detrended = actual - trend;
each weekday's mean detrended value is its seasonal index,
normalised to sum 0; residual = actual - trend - seasonal.
Reconstruction is exact: trend + seasonal + residual = actual on
every day the centred trend exists. Residual std is
PKR 9,156 - below the planted noise sigma
of 9,000 once outliers are removed
(8,399), because the centred-MA
trend absorbs part of each day's noise into itself. Classical
residuals understate the true noise level; do not size safety stock
off them directly.

## Lesson 02 - multiplicative decomposition

Even period needs the 2x12 centred MA (half-weight ends) so the
trend sits on a real month. Seasonal factors are mean
ratio-to-trend per calendar month, normalised to mean 1.
December recovers at 1.138 vs planted
1.151; worst monthly index error is
0.0284 factor points (September,
inflated by the planted x1.09 outlier landing in 1 of only 4
detrended Septembers - monthly indices from 5 years of data rest on
4 observations per phase and are fragile; weekly indices rest on
~157).

## Lesson 03 - centred vs trailing moving average

A trailing average is centred in the past (3 days for a 7-day
window, 13.5 days for 28-day), so on a rising trend it lags. At
7 days the lag (bias PKR -72) is small
next to noise, and MAE vs planted trend is a wash: centred PKR
3,010 vs trailing PKR
3,008. At 28 days the lag dominates:
trailing bias PKR -1,769, MAE PKR
2,080 vs centred MAE PKR
1,588. The centred version's own bias
(PKR 414 at 7 days) comes from the six
promo outliers inflating every window that contains them. Centred
averages use future data and do not exist for the first/last 3 days
(6 missing days; 12
missing months for 2x12): centred = analysis tool, never a live
signal.

## Lesson 04 - seasonal indices vs ground truth

Worst weekly index error PKR 3,123
on a Saturday index of +62,000 planted /
65,123 recovered - the gap is mostly
the six planted Saturday promos leaking into the classical mean
(Lesson 08 fixes exactly this). Normalisation matters: additive
indices must sum to 0 and multiplicative to mean 1, or the seasonal
component silently steals level from the trend.

## Lesson 05 - detrending & deseasonalising

Weekday mean range collapses from PKR
104,085 raw to PKR
630 deseasonalised.
Seasonality explains 28.5%
of daily variance; trend + seasonality together
97.8%. Deseasonalise
before comparing periods; detrend before estimating seasonality -
doing them in the wrong order contaminates both.

## Lesson 06 - residual diagnostics

Daily residual ACF: lag 1 = -0.212, lag 7 =
-0.024 (outliers removed: -0.169
and 0.009). Ljung-Box (hand-rolled,
cross-checked against statsmodels to 4+ decimals): daily lag 14
Q = 193.1, p = 1.38e-33 -
a hard rejection. But the planted noise itself is white by
construction: its lag-1 ACF is -0.002 and
Ljung-Box lag 14 p = 0.85.
The rejection is manufactured by the decomposition: the centred-MA
trend shares each day's noise with neighbouring residuals, inducing
negative lag-1 autocorrelation (monthly lag-12 ACF
-0.133 is the same artefact). Lesson: run
diagnostics, but know your filter's fingerprint before blaming the
data - and never quote classical-residual LB p-values as if the
residuals were raw observations. What diagnostics do find cleanly:
the six largest residuals are exactly the six planted promo days.
Skew 0.96, excess kurtosis
4.34: fat right tail = promos,
not a broken model.

## Lesson 07 - seasonal-naive baseline

56-day holdout MAPE: seasonal naive
1.43%, last-value naive
4.52%, 28-day mean
4.48%. Monthly 12-month holdout:
seasonal naive 9.07% MAPE. Any
model that cannot beat seasonal naive on a seasonal series is
decoration.

## Lesson 08 - STL robust decomposition

statsmodels STL (period 7, robust=True) - real STL, not a
re-implementation. Saturday index: classical error PKR
3,123 vs STL error PKR
1,984; worst weekly index error STL PKR
1,984 vs classical PKR
3,123. Robust weights stop the six
promo Saturdays from inflating every Saturday. STL also estimates
the trend at the edges (MAE PKR 1,534 on
first/last 3 days vs planted) where classical leaves blanks - at
the price of edge estimates that revise as new data arrives.

## Lesson 09 - decomposition-based forecast

Train-only decomposition, linear trend on the last 365
deseasonalised days, add indices back: 56-day MAPE
1.07% vs seasonal naive
1.43%. Monthly (log-linear trend x
factors): 1.56% vs
seasonal naive 9.07%. The win comes
from the trend term seasonal naive lacks; the seasonal shape is the
same information in both.

## Lesson 10 - common traps, measured

- **Leakage.** Seasonal indices estimated on the FULL series, then
  "backtested", flatter MAPE by
  0.008 points
  (1.347% leaky vs
  1.355% honest over
  12 rolling origins). Small here because 3
  years of indices barely move; on short series or shifting
  seasonality it is the whole result. Re-estimate inside every
  backtest fold.
- **Edge effects.** Centred trend is missing
  6 daily / 12
  monthly points; substituting trailing MA at the last day errs by
  PKR -1,605 vs planted trend.
  The most decision-relevant point (today) is exactly where
  classical decomposition is blind.
- **Additive vs multiplicative.** On the growing monthly series the
  additive model's residual std grows in PKR terms from
  273,520 to
  293,597 between halves,
  while the multiplicative residual factor std is flat
  (1.81% ->
  1.80%). Honest caveat: the
  additive residual CV actually falls slightly
  (2.06% ->
  1.83%) because noise, not
  seasonal mismatch, dominates at this growth rate - one diagnostic
  alone would acquit the wrong model. If seasonal swings scale with
  level, model ratios; if they are fixed PKR amounts, model
  differences; confirm with out-of-sample error (Lesson 09), not
  one in-sample statistic.

## Honest limits

Planted structure is clean (fixed indices, linear-ish trend, iid
noise) so recovery errors here are a floor, not a promise: real
series have evolving seasonality, calendar effects (Eid, Ramadan,
month length), level shifts and autocorrelated noise. Classical
indices assume seasonality never changes; STL relaxes that but its
edge trend revises. Decomposition forecasts extrapolate the recent
trend blindly - no promotions, price or stock information.
