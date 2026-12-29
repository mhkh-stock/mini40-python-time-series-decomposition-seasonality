"""Shared paths + decomposition maths for Mini #40 (SAMPLE data).

Classical decomposition, ACF and Ljung-Box are implemented here from
first principles (numpy only) so the method is visible, not a black
box. statsmodels is used only where it is the honest tool for the job:
STL robust decomposition (Lesson 08) and as a cross-check on the
hand-rolled Ljung-Box p-values (Lesson 06).

The SQLite database is a rebuildable scratch artefact (never
uploaded): raw CSVs -> daily/monthly tables -> component tables.
"""
import csv
import math
import sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"
DB_PATH = ROOT / "data" / "cedar_counter_SAMPLE.db"
STORE = "Cedar Counter"


def read_daily():
    with (RAW / "daily_revenue_SAMPLE.csv").open(
            newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    dates = [r["date"] for r in rows]
    y = np.array([float(r["revenue_pkr"]) for r in rows])
    return dates, y


def read_monthly():
    with (RAW / "monthly_revenue_SAMPLE.csv").open(
            newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    labels = [r["month"] for r in rows]
    y = np.array([float(r["revenue_pkr"]) for r in rows])
    return labels, y


def centered_ma(y, period):
    """Centered moving average trend.

    Odd period: simple mean of the `period` points centred on t.
    Even period: 2 x period MA (half weight on both ends) so the
    average sits on an actual time point. Edges are NaN: a centred
    average honestly does not exist there (Lesson 03/10).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    trend = np.full(n, np.nan)
    if period % 2 == 1:
        half = period // 2
        kernel = np.ones(period) / period
        conv = np.convolve(y, kernel, mode="valid")
        trend[half:half + len(conv)] = conv
    else:
        half = period // 2
        kernel = np.ones(period + 1) / period
        kernel[0] = kernel[-1] = 0.5 / period
        conv = np.convolve(y, kernel, mode="valid")
        trend[half:half + len(conv)] = conv
    return trend


def trailing_ma(y, window):
    """Trailing (past-only) moving average; NaN until window fills."""
    y = np.asarray(y, dtype=float)
    out = np.full(len(y), np.nan)
    csum = np.concatenate([[0.0], np.cumsum(y)])
    out[window - 1:] = (csum[window:] - csum[:-window]) / window
    return out


def classical_decompose(y, period, model="additive", phase0=0):
    """Classical decomposition. Returns dict of arrays + indices.

    phase0 is the seasonal phase of y[0] (0=Mon for daily starting
    Monday, 0=Jan for monthly starting January). Additive indices
    are normalised to sum 0; multiplicative to mean 1. Residual is
    NaN at the edges where the centred trend does not exist, and
    trend+seasonal+residual == y exactly wherever trend exists
    (additive) / trend*seasonal*residual == y (multiplicative).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    phase = (np.arange(n) + phase0) % period
    trend = centered_ma(y, period)
    if model == "additive":
        detrended = y - trend
    elif model == "multiplicative":
        detrended = y / trend
    else:
        raise ValueError(model)
    indices = np.full(period, np.nan)
    for p in range(period):
        vals = detrended[(phase == p) & ~np.isnan(detrended)]
        indices[p] = vals.mean()
    if model == "additive":
        indices = indices - indices.mean()
        seasonal = indices[phase]
        residual = y - trend - seasonal
    else:
        indices = indices / indices.mean()
        seasonal = indices[phase]
        residual = y / (trend * seasonal)
    return {"trend": trend, "seasonal": seasonal, "residual": residual,
            "indices": indices, "detrended": detrended, "phase": phase}


def acf(x, max_lag):
    """Sample autocorrelation, lags 0..max_lag (biased estimator,
    divisor n - the standard ACF-plot definition)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    centred = x - x.mean()
    denom = float(centred @ centred)
    return np.array([1.0] + [
        float(centred[k:] @ centred[:-k]) / denom
        for k in range(1, max_lag + 1)])


def _gammaincc(a, x):
    """Regularised upper incomplete gamma Q(a, x), Numerical Recipes
    series / continued-fraction split. Gives chi-square survival."""
    if x < 0 or a <= 0:
        raise ValueError((a, x))
    if x == 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:                       # series for P, return 1-P
        ap, total, delta = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-15:
                break
        return 1.0 - total * math.exp(-x + a * math.log(x) - gln)
    tiny = 1e-300                         # continued fraction for Q
    b, c, d = x + 1.0 - a, 1.0 / tiny, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x, dof):
    return _gammaincc(dof / 2.0, x / 2.0)


def ljung_box(x, lags):
    """Ljung-Box Q and p-value, hand-rolled: Q = n(n+2) *
    sum(r_k^2 / (n-k)), compared to chi-square(lags)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    r = acf(x, lags)[1:]
    q = n * (n + 2) * float(np.sum(r ** 2 / (n - np.arange(1, lags + 1))))
    return q, chi2_sf(q, lags)


def error_metrics(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    err = actual - forecast
    return {"mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mape_pct": float(np.mean(np.abs(err / actual)) * 100.0),
            "bias": float(np.mean(err))}


def seasonal_naive(train, horizon, period):
    """Seasonal-naive forecast: repeat the last observed cycle."""
    train = np.asarray(train, dtype=float)
    idx = [len(train) + h - period * math.ceil((h + 1) / period)
           for h in range(horizon)]
    return train[idx]


def build_db(daily_dates, daily_y, daily_dec, monthly_labels,
             monthly_y, monthly_dec):
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE daily_revenue (date TEXT PRIMARY KEY,"
                " revenue_pkr REAL, trend_pkr REAL, seasonal_pkr REAL,"
                " residual_pkr REAL)")
    con.executemany(
        "INSERT INTO daily_revenue VALUES (?,?,?,?,?)",
        [(daily_dates[i], float(daily_y[i]),
          None if np.isnan(daily_dec["trend"][i])
          else float(daily_dec["trend"][i]),
          float(daily_dec["seasonal"][i]),
          None if np.isnan(daily_dec["residual"][i])
          else float(daily_dec["residual"][i]))
         for i in range(len(daily_y))])
    con.execute("CREATE TABLE monthly_revenue (month TEXT PRIMARY KEY,"
                " revenue_pkr REAL, trend_pkr REAL,"
                " seasonal_factor REAL, residual_factor REAL)")
    con.executemany(
        "INSERT INTO monthly_revenue VALUES (?,?,?,?,?)",
        [(monthly_labels[i], float(monthly_y[i]),
          None if np.isnan(monthly_dec["trend"][i])
          else float(monthly_dec["trend"][i]),
          float(monthly_dec["seasonal"][i]),
          None if np.isnan(monthly_dec["residual"][i])
          else float(monthly_dec["residual"][i]))
         for i in range(len(monthly_y))])
    con.commit()
    return con
