"""Build Mini #40 end to end (SAMPLE data, fictional Cedar Counter).

Regenerates raw data, SQLite scratch DB, 10 lesson CSVs, 3 charts,
Excel workbook, guide (MD + PDF), README, DOCUMENTATION, data README,
cheatsheet and outputs/summary.json. Run src/checks.py afterwards for
independent verification.
"""
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.seasonal import STL
from statsmodels.stats.diagnostic import acorr_ljungbox

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_data as gd
from common import (DOCS, OUT, ROOT, acf, build_db, centered_ma,
                    classical_decompose, error_metrics, ljung_box,
                    read_daily, read_monthly, seasonal_naive,
                    trailing_ma)

LESSONS = [
    ("lesson_01_classical_additive", "Classical additive decomposition",
     "Split daily revenue into trend + weekly seasonal + residual",
     "2x7-style centred MA (odd period), detrended weekday means, "
     "indices normalised to sum 0"),
    ("lesson_02_multiplicative", "Multiplicative decomposition",
     "Split monthly revenue into trend x seasonal x residual",
     "2x12 centred MA, ratio-to-trend month means, indices mean 1"),
    ("lesson_03_centered_moving_average", "Centred moving-average trend",
     "Why the trend filter must be centred, and what trailing costs",
     "Trailing vs centred 7/28-day MA scored against planted trend"),
    ("lesson_04_seasonal_indices", "Seasonal indices (weekly + monthly)",
     "Recovered indices vs the planted ground truth",
     "Index recovery error in PKR / factor points"),
    ("lesson_05_detrend_deseasonalise", "Detrending & deseasonalising",
     "Remove one component at a time and measure what is left",
     "Variance reduction; weekday-mean range before/after"),
    ("lesson_06_residual_diagnostics", "Residual diagnostics",
     "Is anything systematic left in the residuals?",
     "Hand-rolled ACF + Ljung-Box, cross-checked vs statsmodels"),
    ("lesson_07_seasonal_naive", "Seasonal-naive baseline",
     "The baseline every fancier forecast must beat",
     "Holdout MAE/RMSE/MAPE: seasonal naive vs naive vs mean"),
    ("lesson_08_stl_robust", "STL robust decomposition",
     "Does robust STL resist the planted Saturday promos?",
     "statsmodels STL (robust) vs classical, vs planted truth"),
    ("lesson_09_decomposition_forecast", "Decomposition-based forecast",
     "Trend extrapolation + seasonal indices vs seasonal naive",
     "56-day and 12-month holdout forecasts, honest errors"),
    ("lesson_10_common_traps", "Common traps",
     "Leakage, edge effects, additive-vs-multiplicative choice",
     "Each trap measured in PKR / MAPE points, not just described"),
]

HOLDOUT_DAYS = 56
HOLDOUT_MONTHS = 12


def fmt(x, nd=0):
    return f"{x:,.{nd}f}"


def write_csv(name, header, rows):
    path = OUT / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return header, len(rows)


def num(x, nd=2):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) \
        else round(float(x), nd)


def decomp_forecast_daily(train_y, horizon):
    """Classical additive decomp on train only; linear trend fit on
    the last 365 deseasonalised train days; add seasonal indices."""
    dec = classical_decompose(train_y, 7, "additive", phase0=0)
    deseason = train_y - dec["seasonal"]
    t = np.arange(len(train_y), dtype=float)
    slope, intercept = np.polyfit(t[-365:], deseason[-365:], 1)
    future_t = np.arange(len(train_y), len(train_y) + horizon,
                         dtype=float)
    phase = (np.arange(len(train_y), len(train_y) + horizon)) % 7
    return intercept + slope * future_t + dec["indices"][phase], dec


def decomp_forecast_monthly(train_y, horizon):
    """Multiplicative decomp on train only; log-linear trend fit on
    deseasonalised train; multiply seasonal factors."""
    dec = classical_decompose(train_y, 12, "multiplicative", phase0=0)
    deseason = train_y / dec["seasonal"]
    t = np.arange(len(train_y), dtype=float)
    slope, intercept = np.polyfit(t, np.log(deseason), 1)
    future_t = np.arange(len(train_y), len(train_y) + horizon,
                         dtype=float)
    phase = np.arange(len(train_y), len(train_y) + horizon) % 12
    return np.exp(intercept + slope * future_t) * dec["indices"][phase], dec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    planted_d, planted_m = gd.write_raw()
    dates, y = read_daily()
    labels, ym = read_monthly()
    weekday = planted_d["weekday"]
    outlier_mask = planted_d["outlier"] > 0

    dec_d = classical_decompose(y, 7, "additive", phase0=0)
    dec_m = classical_decompose(ym, 12, "multiplicative", phase0=0)
    con = build_db(dates, y, dec_d, labels, ym, dec_m)
    db_counts = [con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                 for t in ("daily_revenue", "monthly_revenue")]
    con.close()

    lesson_meta = {}
    S = {}

    # ---- Lesson 01: classical additive (daily) -------------------
    rows = []
    for i in range(len(y)):
        recon = (dec_d["trend"][i] + dec_d["seasonal"][i]
                 + dec_d["residual"][i])
        rows.append([dates[i], gd.WEEKDAY_NAMES[weekday[i]], int(y[i]),
                     num(dec_d["trend"][i]), num(dec_d["seasonal"][i]),
                     num(dec_d["residual"][i]), num(recon),
                     num(planted_d["trend"][i]),
                     num(planted_d["seasonal"][i])])
    lesson_meta[LESSONS[0][0]] = write_csv(
        LESSONS[0][0],
        ["date", "weekday", "revenue_pkr", "trend_cma7_pkr",
         "seasonal_pkr", "residual_pkr", "reconstructed_pkr",
         "planted_trend_pkr", "planted_seasonal_pkr"], rows)
    resid_d = dec_d["residual"][~np.isnan(dec_d["residual"])]
    S["daily_residual_std"] = float(resid_d.std(ddof=1))
    S["daily_residual_std_no_outliers"] = float(
        dec_d["residual"][~np.isnan(dec_d["residual"])
                          & ~outlier_mask].std(ddof=1))
    S["weekly_index_max_abs_error"] = float(np.max(np.abs(
        dec_d["indices"] - gd.WEEKLY_SEASONAL)))
    S["weekly_indices_recovered"] = [round(v, 2)
                                     for v in dec_d["indices"]]

    # ---- Lesson 02: multiplicative (monthly) ---------------------
    rows = []
    for i in range(len(ym)):
        recon = (dec_m["trend"][i] * dec_m["seasonal"][i]
                 * dec_m["residual"][i])
        rows.append([labels[i], gd.MONTH_NAMES[i % 12], int(ym[i]),
                     num(dec_m["trend"][i]), num(dec_m["seasonal"][i], 6),
                     num(dec_m["residual"][i], 6), num(recon),
                     num(planted_m["trend"][i]),
                     num(planted_m["seasonal"][i], 6)])
    lesson_meta[LESSONS[1][0]] = write_csv(
        LESSONS[1][0],
        ["month", "month_name", "revenue_pkr", "trend_cma12_pkr",
         "seasonal_factor", "residual_factor", "reconstructed_pkr",
         "planted_trend_pkr", "planted_seasonal_factor"], rows)
    S["monthly_index_max_abs_error"] = float(np.max(np.abs(
        dec_m["indices"] - gd.MONTHLY_SEASONAL)))
    S["monthly_indices_recovered"] = [round(v, 6)
                                      for v in dec_m["indices"]]
    S["monthly_residual_factor_std"] = float(
        dec_m["residual"][~np.isnan(dec_m["residual"])].std(ddof=1))

    # ---- Lesson 03: centred vs trailing MA -----------------------
    trail7, cent7 = trailing_ma(y, 7), centered_ma(y, 7)
    trail28, cent28 = trailing_ma(y, 28), centered_ma(y, 28)
    rows = [[dates[i], int(y[i]), num(trail7[i]), num(cent7[i]),
             num(trail28[i]), num(cent28[i]),
             num(planted_d["trend"][i]),
             num(trail7[i] - planted_d["trend"][i]),
             num(cent7[i] - planted_d["trend"][i])]
            for i in range(len(y))]
    lesson_meta[LESSONS[2][0]] = write_csv(
        LESSONS[2][0],
        ["date", "revenue_pkr", "trailing7_pkr", "centered7_pkr",
         "trailing28_pkr", "centered28_pkr", "planted_trend_pkr",
         "trailing7_error_pkr", "centered7_error_pkr"], rows)

    def mae_vs_planted(est):
        ok = ~np.isnan(est)
        return float(np.mean(np.abs(est[ok] - planted_d["trend"][ok]))), \
            float(np.mean(est[ok] - planted_d["trend"][ok]))

    S["trailing7_trend_mae"], S["trailing7_trend_bias"] = \
        mae_vs_planted(trail7)
    S["centered7_trend_mae"], S["centered7_trend_bias"] = \
        mae_vs_planted(cent7)
    S["trailing28_trend_mae"], S["trailing28_trend_bias"] = \
        mae_vs_planted(trail28)
    S["centered28_trend_mae"], S["centered28_trend_bias"] = \
        mae_vs_planted(cent28)
    S["centered7_edge_nan"] = int(np.isnan(cent7).sum())
    S["centered12_monthly_edge_nan"] = int(
        np.isnan(centered_ma(ym, 12)).sum())

    # ---- Lesson 04: seasonal indices vs planted ------------------
    rows = []
    for p in range(7):
        rows.append(["daily_weekly", gd.WEEKDAY_NAMES[p],
                     round(float(dec_d["indices"][p]), 2),
                     float(gd.WEEKLY_SEASONAL[p]),
                     round(float(dec_d["indices"][p]
                                 - gd.WEEKLY_SEASONAL[p]), 2)])
    for p in range(12):
        rows.append(["monthly", gd.MONTH_NAMES[p],
                     round(float(dec_m["indices"][p]), 6),
                     round(float(gd.MONTHLY_SEASONAL[p]), 6),
                     round(float(dec_m["indices"][p]
                                 - gd.MONTHLY_SEASONAL[p]), 6)])
    lesson_meta[LESSONS[3][0]] = write_csv(
        LESSONS[3][0],
        ["series", "phase", "recovered_index", "planted_index",
         "error"], rows)
    S["saturday_index_recovered"] = float(dec_d["indices"][5])
    S["december_index_recovered"] = float(dec_m["indices"][11])
    S["december_index_planted"] = float(gd.MONTHLY_SEASONAL[11])

    # ---- Lesson 05: detrend / deseasonalise ----------------------
    deseason_d = y - dec_d["seasonal"]
    detrended_d = dec_d["detrended"]
    rows = [[dates[i], gd.WEEKDAY_NAMES[weekday[i]], int(y[i]),
             num(deseason_d[i]), num(detrended_d[i]),
             num(dec_d["trend"][i])] for i in range(len(y))]
    lesson_meta[LESSONS[4][0]] = write_csv(
        LESSONS[4][0],
        ["date", "weekday", "revenue_pkr", "deseasonalised_pkr",
         "detrended_pkr", "trend_cma7_pkr"], rows)
    wd_means_raw = np.array([y[weekday == p].mean() for p in range(7)])
    wd_means_des = np.array(
        [deseason_d[weekday == p].mean() for p in range(7)])
    S["weekday_mean_range_raw"] = float(wd_means_raw.max()
                                        - wd_means_raw.min())
    S["weekday_mean_range_deseasonalised"] = float(
        wd_means_des.max() - wd_means_des.min())
    ok = ~np.isnan(dec_d["trend"])
    S["daily_variance_raw"] = float(y[ok].var(ddof=1))
    S["daily_variance_deseasonalised"] = float(
        deseason_d[ok].var(ddof=1))
    S["daily_variance_residual"] = float(resid_d.var(ddof=1))
    S["variance_explained_by_seasonal_pct"] = float(
        100 * (1 - deseason_d[ok].var(ddof=1) / y[ok].var(ddof=1)))
    S["variance_explained_by_trend_seasonal_pct"] = float(
        100 * (1 - resid_d.var(ddof=1) / y[ok].var(ddof=1)))

    # ---- Lesson 06: residual diagnostics -------------------------
    resid_clean = dec_d["residual"].copy()
    resid_clean[outlier_mask] = np.nan
    acf_d = acf(dec_d["residual"], 28)
    acf_dc = acf(resid_clean, 28)
    acf_m = acf(dec_m["residual"] - 1.0, 24)
    rows = [[lag, round(float(acf_d[lag]), 6),
             round(float(acf_dc[lag]), 6),
             round(float(acf_m[lag]), 6) if lag <= 24 else ""]
            for lag in range(1, 29)]
    lesson_meta[LESSONS[5][0]] = write_csv(
        LESSONS[5][0],
        ["lag", "acf_daily_residual", "acf_daily_residual_no_outliers",
         "acf_monthly_residual"], rows)
    S["acf_daily_lag1"] = float(acf_d[1])
    S["acf_daily_lag7"] = float(acf_d[7])
    S["acf_daily_clean_lag1"] = float(acf_dc[1])
    S["acf_daily_clean_lag7"] = float(acf_dc[7])
    S["acf_monthly_lag1"] = float(acf_m[1])
    S["acf_monthly_lag12"] = float(acf_m[12])
    lb = {}
    for name, series in [("daily", dec_d["residual"]),
                         ("daily_no_outliers", resid_clean),
                         ("monthly", dec_m["residual"] - 1.0)]:
        for lags in ([7, 14, 28] if name != "monthly" else [12, 24]):
            q, p = ljung_box(series, lags)
            lb[f"{name}_lag{lags}"] = {"q": round(q, 4),
                                       "p_value": p}
    # statsmodels cross-check on the same residuals (manual vs library)
    sm = acorr_ljungbox(dec_d["residual"][~np.isnan(dec_d["residual"])],
                        lags=[7, 14, 28], return_df=True)
    S["ljung_box"] = lb
    S["ljung_box_statsmodels_daily"] = {
        f"lag{lags}": {"q": round(float(sm.loc[lags, "lb_stat"]), 4),
                       "p_value": float(sm.loc[lags, "lb_pvalue"])}
        for lags in (7, 14, 28)}
    r = resid_d
    S["daily_residual_skew"] = float(
        np.mean(((r - r.mean()) / r.std(ddof=0)) ** 3))
    S["daily_residual_excess_kurtosis"] = float(
        np.mean(((r - r.mean()) / r.std(ddof=0)) ** 4) - 3)
    top = np.argsort(-np.abs(dec_d["residual"]))[:6]
    S["largest_residual_dates"] = sorted(dates[i] for i in top)
    S["planted_outlier_dates"] = sorted(
        dates[i] for i in np.where(outlier_mask)[0])
    # Control: the planted noise itself should look white; classical
    # residuals do not, because the centred-MA trend shares noise
    # with neighbouring residuals (filter-induced autocorrelation).
    acf_noise = acf(planted_d["noise"], 28)
    S["acf_planted_noise_lag1"] = float(acf_noise[1])
    S["acf_planted_noise_lag7"] = float(acf_noise[7])
    qn, pn = ljung_box(planted_d["noise"], 14)
    S["ljung_box_planted_noise_lag14"] = {"q": round(qn, 4),
                                          "p_value": pn}

    # ---- Lesson 07: seasonal-naive baseline ----------------------
    train_d, hold_d = y[:-HOLDOUT_DAYS], y[-HOLDOUT_DAYS:]
    train_m, hold_m = ym[:-HOLDOUT_MONTHS], ym[-HOLDOUT_MONTHS:]
    snaive_d = seasonal_naive(train_d, HOLDOUT_DAYS, 7)
    snaive_m = seasonal_naive(train_m, HOLDOUT_MONTHS, 12)
    rows = []
    for h in range(HOLDOUT_DAYS):
        rows.append(["daily", h + 1, dates[-HOLDOUT_DAYS + h],
                     int(hold_d[h]), num(snaive_d[h]),
                     num(train_d[-1]), num(train_d[-28:].mean())])
    for h in range(HOLDOUT_MONTHS):
        rows.append(["monthly", h + 1, labels[-HOLDOUT_MONTHS + h],
                     int(hold_m[h]), num(snaive_m[h]),
                     num(train_m[-1]), num(train_m[-12:].mean())])
    lesson_meta[LESSONS[6][0]] = write_csv(
        LESSONS[6][0],
        ["series", "step", "period", "actual_pkr",
         "seasonal_naive_pkr", "naive_last_pkr", "mean_forecast_pkr"],
        rows)
    S["snaive_daily"] = error_metrics(hold_d, snaive_d)
    S["naive_daily"] = error_metrics(
        hold_d, np.full(HOLDOUT_DAYS, train_d[-1]))
    S["mean_daily"] = error_metrics(
        hold_d, np.full(HOLDOUT_DAYS, train_d[-28:].mean()))
    S["snaive_monthly"] = error_metrics(hold_m, snaive_m)
    S["naive_monthly"] = error_metrics(
        hold_m, np.full(HOLDOUT_MONTHS, train_m[-1]))

    # ---- Lesson 08: STL robust -----------------------------------
    stl_d = STL(y, period=7, robust=True).fit()
    stl_m = STL(ym, period=12, robust=True).fit()
    stl_weekday_idx = np.array(
        [stl_d.seasonal[weekday == p].mean() for p in range(7)])
    stl_weekday_idx = stl_weekday_idx - stl_weekday_idx.mean()
    stl_month_idx = np.array(
        [stl_m.seasonal[np.arange(len(ym)) % 12 == p].mean()
         for p in range(12)])
    # STL is additive; express monthly STL seasonal as a factor on trend
    stl_month_factor = 1.0 + stl_month_idx / np.mean(stl_m.trend)
    rows = [[dates[i], int(y[i]), num(dec_d["trend"][i]),
             num(dec_d["seasonal"][i]), num(dec_d["residual"][i]),
             num(stl_d.trend[i]), num(stl_d.seasonal[i]),
             num(stl_d.resid[i]), num(planted_d["seasonal"][i]),
             int(outlier_mask[i])] for i in range(len(y))]
    lesson_meta[LESSONS[7][0]] = write_csv(
        LESSONS[7][0],
        ["date", "revenue_pkr", "classical_trend_pkr",
         "classical_seasonal_pkr", "classical_residual_pkr",
         "stl_trend_pkr", "stl_seasonal_pkr", "stl_residual_pkr",
         "planted_seasonal_pkr", "is_planted_outlier"], rows)
    S["stl_weekly_indices"] = [round(v, 2) for v in stl_weekday_idx]
    S["stl_saturday_index"] = float(stl_weekday_idx[5])
    S["stl_weekly_max_abs_error"] = float(np.max(np.abs(
        stl_weekday_idx - gd.WEEKLY_SEASONAL)))
    S["classical_saturday_error"] = float(
        dec_d["indices"][5] - gd.WEEKLY_SEASONAL[5])
    S["stl_saturday_error"] = float(
        stl_weekday_idx[5] - gd.WEEKLY_SEASONAL[5])
    S["stl_residual_std"] = float(np.std(stl_d.resid, ddof=1))
    S["stl_trend_edge_mae"] = float(np.mean(np.abs(
        np.concatenate([stl_d.trend[:3], stl_d.trend[-3:]])
        - np.concatenate([planted_d["trend"][:3],
                          planted_d["trend"][-3:]]))))
    S["stl_monthly_december_factor"] = float(stl_month_factor[11])

    # ---- Lesson 09: decomposition forecast -----------------------
    fc_d, _ = decomp_forecast_daily(train_d, HOLDOUT_DAYS)
    fc_m, _ = decomp_forecast_monthly(train_m, HOLDOUT_MONTHS)
    rows = []
    for h in range(HOLDOUT_DAYS):
        rows.append(["daily", h + 1, dates[-HOLDOUT_DAYS + h],
                     int(hold_d[h]), num(fc_d[h]), num(snaive_d[h]),
                     num(abs(hold_d[h] - fc_d[h])),
                     num(abs(hold_d[h] - snaive_d[h]))])
    for h in range(HOLDOUT_MONTHS):
        rows.append(["monthly", h + 1, labels[-HOLDOUT_MONTHS + h],
                     int(hold_m[h]), num(fc_m[h]), num(snaive_m[h]),
                     num(abs(hold_m[h] - fc_m[h])),
                     num(abs(hold_m[h] - snaive_m[h]))])
    lesson_meta[LESSONS[8][0]] = write_csv(
        LESSONS[8][0],
        ["series", "step", "period", "actual_pkr",
         "decomposition_forecast_pkr", "seasonal_naive_pkr",
         "abs_error_decomposition_pkr", "abs_error_seasonal_naive_pkr"],
        rows)
    S["decomp_forecast_daily"] = error_metrics(hold_d, fc_d)
    S["decomp_forecast_monthly"] = error_metrics(hold_m, fc_m)
    S["forecast_daily_first"] = float(fc_d[0])
    S["forecast_monthly_total"] = float(fc_m.sum())
    S["actual_monthly_holdout_total"] = float(hold_m.sum())

    # ---- Lesson 10: common traps ---------------------------------
    # Trap A leakage: rolling origins, indices from full series (leak)
    # vs train-only (honest). Trend fit identical; only indices differ.
    leak_mapes, honest_mapes = [], []
    for origin in range(len(y) - 364, len(y) - HOLDOUT_DAYS + 1, 28):
        tr, actual = y[:origin], y[origin:origin + HOLDOUT_DAYS]
        honest_fc, _ = decomp_forecast_daily(tr, HOLDOUT_DAYS)
        deseason_leak = tr - dec_d["seasonal"][:origin]
        t = np.arange(origin, dtype=float)
        slope, intercept = np.polyfit(t[-365:], deseason_leak[-365:], 1)
        ft = np.arange(origin, origin + HOLDOUT_DAYS, dtype=float)
        leak_fc = (intercept + slope * ft
                   + dec_d["indices"][np.arange(origin,
                                                origin + HOLDOUT_DAYS) % 7])
        honest_mapes.append(error_metrics(actual, honest_fc)["mape_pct"])
        leak_mapes.append(error_metrics(actual, leak_fc)["mape_pct"])
    # Trap B edge effects: trailing trend at the last day vs planted;
    # centred trend simply absent for first/last 3 days (6 monthly).
    edge_trail_err = float(trail7[-1] - planted_d["trend"][-1])
    # Trap C additive vs multiplicative on the growing monthly series,
    # and multiplicative on the additive-planted daily series.
    dec_m_add = classical_decompose(ym, 12, "additive", phase0=0)
    okm = ~np.isnan(dec_m_add["residual"])
    first_half = np.arange(len(ym)) < len(ym) // 2
    add_resid_cv_early = float(
        dec_m_add["residual"][okm & first_half].std(ddof=1)
        / ym[okm & first_half].mean())
    add_resid_cv_late = float(
        dec_m_add["residual"][okm & ~first_half].std(ddof=1)
        / ym[okm & ~first_half].mean())
    mult_resid_std_early = float(
        (dec_m["residual"][okm & first_half] - 1).std(ddof=1))
    mult_resid_std_late = float(
        (dec_m["residual"][okm & ~first_half] - 1).std(ddof=1))
    dec_d_mult = classical_decompose(y, 7, "multiplicative", phase0=0)
    S["leakage_origins"] = len(leak_mapes)
    S["leakage_mape_leaky"] = float(np.mean(leak_mapes))
    S["leakage_mape_honest"] = float(np.mean(honest_mapes))
    S["edge_trailing7_last_day_error"] = edge_trail_err
    S["monthly_additive_resid_cv_early_pct"] = add_resid_cv_early * 100
    S["monthly_additive_resid_cv_late_pct"] = add_resid_cv_late * 100
    S["monthly_mult_resid_std_early_pct"] = mult_resid_std_early * 100
    S["monthly_mult_resid_std_late_pct"] = mult_resid_std_late * 100
    S["monthly_additive_resid_std_early_pkr"] = float(
        dec_m_add["residual"][okm & first_half].std(ddof=1))
    S["monthly_additive_resid_std_late_pkr"] = float(
        dec_m_add["residual"][okm & ~first_half].std(ddof=1))
    S["daily_mult_saturday_factor"] = float(dec_d_mult["indices"][5])
    S["daily_mult_resid_std_pct"] = float(
        (dec_d_mult["residual"][~np.isnan(dec_d_mult["residual"])]
         - 1).std(ddof=1) * 100)
    rows = [
        ["leakage", "seasonal indices from FULL series (leaky)",
         "mean MAPE % over rolling origins",
         round(S["leakage_mape_leaky"], 4),
         f"{len(leak_mapes)} origins, 56-day horizon; indices saw "
         "the holdout"],
        ["leakage", "seasonal indices from train only (honest)",
         "mean MAPE % over rolling origins",
         round(S["leakage_mape_honest"], 4),
         "same trend fit; only the indices differ"],
        ["leakage", "leakage optimism (honest - leaky)",
         "MAPE points",
         round(S["leakage_mape_honest"] - S["leakage_mape_leaky"], 4),
         "positive = leakage flattered the backtest"],
        ["edge_effects", "centred 7-day MA missing days (daily)",
         "days with no trend", S["centered7_edge_nan"],
         "3 at each end; classical residual undefined there"],
        ["edge_effects", "2x12 centred MA missing months",
         "months with no trend", S["centered12_monthly_edge_nan"],
         "6 at each end of the 60-month series"],
        ["edge_effects", "trailing-7 trend error on last day",
         "PKR vs planted trend", round(edge_trail_err, 2),
         "trailing average lags a rising trend"],
        ["edge_effects", "STL trend MAE on first/last 3 days",
         "PKR vs planted trend", round(S["stl_trend_edge_mae"], 2),
         "STL estimates edges instead of leaving them blank"],
        ["model_choice", "monthly additive residual std, first half",
         "PKR", round(S["monthly_additive_resid_std_early_pkr"], 2),
         "additive model on a growing series"],
        ["model_choice", "monthly additive residual std, second half",
         "PKR", round(S["monthly_additive_resid_std_late_pkr"], 2),
         "PKR spread grows with level; additive assumes it cannot"],
        ["model_choice", "monthly additive residual CV, first half",
         "% of mean revenue",
         round(S["monthly_additive_resid_cv_early_pct"], 4),
         "relative spread is the honest comparison"],
        ["model_choice", "monthly additive residual CV, second half",
         "% of mean revenue",
         round(S["monthly_additive_resid_cv_late_pct"], 4),
         "CV alone does not convict additive here - see guide"],
        ["model_choice", "monthly multiplicative residual std, 1st half",
         "% (factor-1)", round(S["monthly_mult_resid_std_early_pct"], 4),
         "multiplicative matches the planted structure"],
        ["model_choice", "monthly multiplicative residual std, 2nd half",
         "% (factor-1)", round(S["monthly_mult_resid_std_late_pct"], 4),
         "stable across halves = right model family"],
        ["model_choice", "daily multiplicative Saturday factor",
         "factor", round(S["daily_mult_saturday_factor"], 6),
         "daily truth is additive +62,000 PKR; factor drifts as "
         "trend grows"],
        ["model_choice", "daily multiplicative residual std",
         "% (factor-1)", round(S["daily_mult_resid_std_pct"], 4),
         "compare additive residual std in Lesson 01"],
    ]
    lesson_meta[LESSONS[9][0]] = write_csv(
        LESSONS[9][0], ["trap", "variant", "metric", "value", "note"],
        rows)

    # ---- headline summary ----------------------------------------
    headline = {
        "business": "Cedar Counter (fictional, SAMPLE)",
        "daily_range": [dates[0], dates[-1]],
        "daily_rows": len(y),
        "monthly_range": [labels[0], labels[-1]],
        "monthly_rows": len(ym),
        "daily_total_revenue_pkr": int(y.sum()),
        "daily_mean_revenue_pkr": round(float(y.mean()), 2),
        "monthly_total_revenue_pkr": int(ym.sum()),
        "db_rows": db_counts,
        "lessons": 10,
        **{k: (round(v, 4) if isinstance(v, float) else v)
           for k, v in S.items()},
    }
    summary = {
        "headline": headline,
        "lessons": {
            name: {"title": title, "question": q, "concept": c,
                   "rows": lesson_meta[name][1],
                   "columns": lesson_meta[name][0]}
            for name, title, q, c in LESSONS},
        "raw_row_counts": {
            "daily_revenue_SAMPLE.csv": len(y),
            "monthly_revenue_SAMPLE.csv": len(ym),
            "ground_truth_SAMPLE.csv": len(y) + len(ym)},
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    make_charts(dates, y, dec_d, labels, ym, dec_m, fc_d, snaive_d,
                hold_d, acf_dc)
    make_workbook(summary)
    guide = guide_text(headline)
    (OUT / "decomposition_guide.md").write_text(guide, encoding="utf-8")
    make_pdf(headline)
    write_docs(headline, lesson_meta)
    print(f"built Mini #40: daily {len(y)} rows, monthly {len(ym)} rows")
    print(f"weekly index max error PKR "
          f"{headline['weekly_index_max_abs_error']:,.0f}; monthly "
          f"{headline['monthly_index_max_abs_error']:.4f}")
    print(f"decomp forecast daily MAPE "
          f"{headline['decomp_forecast_daily']['mape_pct']:.2f}% vs "
          f"seasonal-naive {headline['snaive_daily']['mape_pct']:.2f}%")
    return headline


def make_charts(dates, y, dec_d, labels, ym, dec_m, fc_d, snaive_d,
                hold_d, acf_dc):
    x = np.arange(len(y))
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(x, y / 1e3, lw=0.5, color="#7f7f7f", label="actual")
    axes[0].plot(x, dec_d["trend"] / 1e3, lw=1.6, color="#1f77b4",
                 label="centred-MA trend")
    axes[0].set_ylabel("PKR '000")
    axes[0].set_title("Cedar Counter daily revenue - classical "
                      "additive decomposition (SAMPLE)")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].plot(x, dec_d["seasonal"] / 1e3, lw=0.7, color="#2ca02c")
    axes[1].set_ylabel("seasonal\nPKR '000")
    axes[2].plot(x, (y - dec_d["seasonal"]) / 1e3, lw=0.5,
                 color="#9467bd", label="deseasonalised")
    axes[2].plot(x, dec_d["trend"] / 1e3, lw=1.4, color="#1f77b4")
    axes[2].set_ylabel("PKR '000")
    axes[2].legend(loc="upper left", fontsize=8)
    axes[3].plot(x, dec_d["residual"] / 1e3, lw=0.5, color="#d62728")
    axes[3].axhline(0, color="k", lw=0.7)
    axes[3].set_ylabel("residual\nPKR '000")
    axes[3].set_xlabel("day index (2024-01-01 = 0)")
    fig.tight_layout()
    fig.savefig(OUT / "chart_daily_decomposition.png", dpi=130)
    plt.close(fig)

    xm = np.arange(len(ym))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(xm, ym / 1e6, marker="o", ms=3, label="actual")
    axes[0, 0].plot(xm, dec_m["trend"] / 1e6, lw=1.8,
                    label="2x12 centred trend")
    axes[0, 0].set_title("Monthly revenue (PKR millions, SAMPLE)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].bar(gd.MONTH_NAMES, dec_m["indices"], color="#2ca02c",
                   label="recovered")
    axes[0, 1].plot(gd.MONTH_NAMES, gd.MONTHLY_SEASONAL, "ko-",
                    label="planted")
    axes[0, 1].axhline(1.0, color="k", lw=0.7)
    axes[0, 1].set_title("Monthly seasonal factors")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].tick_params(axis="x", rotation=45)
    axes[1, 0].bar(gd.WEEKDAY_NAMES,
                   np.array(dec_d["indices"]) / 1e3, color="#1f77b4",
                   label="recovered")
    axes[1, 0].plot(gd.WEEKDAY_NAMES, gd.WEEKLY_SEASONAL / 1e3, "ko-",
                    label="planted")
    axes[1, 0].axhline(0, color="k", lw=0.7)
    axes[1, 0].set_title("Weekly seasonal indices (PKR '000)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].bar(np.arange(1, 29), acf_dc[1:], color="#9467bd")
    bound = 1.96 / math.sqrt(len(y))
    axes[1, 1].axhline(bound, color="r", ls="--", lw=0.9)
    axes[1, 1].axhline(-bound, color="r", ls="--", lw=0.9)
    axes[1, 1].set_title("Daily residual ACF (outliers removed)")
    axes[1, 1].set_xlabel("lag (days)")
    fig.tight_layout()
    fig.savefig(OUT / "chart_seasonal_indices_acf.png", dpi=130)
    plt.close(fig)

    h = np.arange(1, len(hold_d) + 1)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
    axes[0].plot(h, hold_d / 1e3, "k-o", ms=3, label="actual")
    axes[0].plot(h, fc_d / 1e3, "-o", ms=3, color="#1f77b4",
                 label="decomposition forecast")
    axes[0].plot(h, snaive_d / 1e3, "-o", ms=3, color="#d62728",
                 label="seasonal naive")
    axes[0].set_title("56-day holdout forecast (PKR '000, SAMPLE)")
    axes[0].set_xlabel("horizon step (days)")
    axes[0].legend(fontsize=8)
    axes[1].bar(h, (hold_d - fc_d) / 1e3, color="#1f77b4",
                label="decomposition error")
    axes[1].bar(h, (hold_d - snaive_d) / 1e3, color="#d62728",
                alpha=0.55, label="seasonal-naive error")
    axes[1].axhline(0, color="k", lw=0.7)
    axes[1].set_xlabel("horizon step (days)")
    axes[1].set_ylabel("error PKR '000")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_forecast_holdout.png", dpi=130)
    plt.close(fig)


def make_workbook(summary):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    bold = Font(bold=True)

    def sheet(name, header, rows, widths):
        ws = wb.create_sheet(name)
        ws.append(header)
        for c in ws[1]:
            c.font = bold
        for r in rows:
            ws.append(r)
        ws.freeze_panes = "A2"
        for i, wdt in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = wdt
        return ws

    h = summary["headline"]
    ws = wb.active
    ws.title = "summary"
    ws.append(["measure", "value"])
    for c in ws[1]:
        c.font = bold
    flat = [("business", h["business"]),
            ("daily_rows", h["daily_rows"]),
            ("monthly_rows", h["monthly_rows"]),
            ("daily_total_revenue_pkr", h["daily_total_revenue_pkr"]),
            ("weekly_index_max_abs_error_pkr",
             h["weekly_index_max_abs_error"]),
            ("monthly_index_max_abs_error",
             h["monthly_index_max_abs_error"]),
            ("daily_residual_std_pkr", h["daily_residual_std"]),
            ("decomp_forecast_daily_mape_pct",
             h["decomp_forecast_daily"]["mape_pct"]),
            ("snaive_daily_mape_pct", h["snaive_daily"]["mape_pct"]),
            ("decomp_forecast_monthly_mape_pct",
             h["decomp_forecast_monthly"]["mape_pct"]),
            ("snaive_monthly_mape_pct",
             h["snaive_monthly"]["mape_pct"]),
            ("leakage_mape_leaky", h["leakage_mape_leaky"]),
            ("leakage_mape_honest", h["leakage_mape_honest"])]
    for r in flat:
        ws.append(list(r))
    ws.column_dimensions["A"].width = 42
    ws.column_dimensions["B"].width = 30

    sheet("lessons", ["lesson", "title", "rows"],
          [[k, v["title"], v["rows"]]
           for k, v in summary["lessons"].items()], [44, 46, 10])
    with (OUT / "lesson_04_seasonal_indices.csv").open(
            newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    sheet("seasonal_indices", rows[0],
          [[r[0], r[1], float(r[2]), float(r[3]), float(r[4])]
           for r in rows[1:]], [16, 10, 18, 18, 16])
    lb_rows = [[k, v["q"], v["p_value"]]
               for k, v in h["ljung_box"].items()]
    sheet("diagnostics", ["test", "ljung_box_Q", "p_value"], lb_rows,
          [28, 16, 18])
    with (OUT / "lesson_09_decomposition_forecast.csv").open(
            newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    sheet("forecast", rows[0],
          [[r[0], int(r[1]), r[2]] + [float(v) for v in r[3:]]
           for r in rows[1:]], [12, 8, 12, 16, 26, 20, 24, 24])
    with (OUT / "lesson_10_common_traps.csv").open(
            newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    sheet("traps", rows[0],
          [[r[0], r[1], r[2], float(r[3]), r[4]] for r in rows[1:]],
          [16, 46, 34, 16, 60])
    wb.save(OUT / "decomposition_workbook.xlsx")


def guide_text(h):
    lb = h["ljung_box"]
    return f"""# Time-series decomposition & seasonality guide (Mini #40, SAMPLE)

Cedar Counter is fictional; every number below is SAMPLE data with
planted ground truth, so each method is scored against what was
actually put into the series - not against how plausible it looks.

## The two series

- Daily revenue {h['daily_range'][0]} to {h['daily_range'][1]}
  ({h['daily_rows']:,} days), planted ADDITIVE: trend + weekly
  seasonal (Saturday +62,000 PKR, Monday -38,000) + noise
  (sigma 9,000) + six Saturday promo outliers (+65,000).
- Monthly revenue {h['monthly_range'][0]} to {h['monthly_range'][1]}
  ({h['monthly_rows']} months), planted MULTIPLICATIVE: trend growing
  0.8%/month x seasonal factor (December peak) x noise (1.5%).

## Lesson 01 - classical additive decomposition

Trend = centred 7-day moving average; detrended = actual - trend;
each weekday's mean detrended value is its seasonal index,
normalised to sum 0; residual = actual - trend - seasonal.
Reconstruction is exact: trend + seasonal + residual = actual on
every day the centred trend exists. Residual std is
PKR {h['daily_residual_std']:,.0f} - below the planted noise sigma
of 9,000 once outliers are removed
({h['daily_residual_std_no_outliers']:,.0f}), because the centred-MA
trend absorbs part of each day's noise into itself. Classical
residuals understate the true noise level; do not size safety stock
off them directly.

## Lesson 02 - multiplicative decomposition

Even period needs the 2x12 centred MA (half-weight ends) so the
trend sits on a real month. Seasonal factors are mean
ratio-to-trend per calendar month, normalised to mean 1.
December recovers at {h['december_index_recovered']:.3f} vs planted
{h['december_index_planted']:.3f}; worst monthly index error is
{h['monthly_index_max_abs_error']:.4f} factor points (September,
inflated by the planted x1.09 outlier landing in 1 of only 4
detrended Septembers - monthly indices from 5 years of data rest on
4 observations per phase and are fragile; weekly indices rest on
~157).

## Lesson 03 - centred vs trailing moving average

A trailing average is centred in the past (3 days for a 7-day
window, 13.5 days for 28-day), so on a rising trend it lags. At
7 days the lag (bias PKR {h['trailing7_trend_bias']:,.0f}) is small
next to noise, and MAE vs planted trend is a wash: centred PKR
{h['centered7_trend_mae']:,.0f} vs trailing PKR
{h['trailing7_trend_mae']:,.0f}. At 28 days the lag dominates:
trailing bias PKR {h['trailing28_trend_bias']:,.0f}, MAE PKR
{h['trailing28_trend_mae']:,.0f} vs centred MAE PKR
{h['centered28_trend_mae']:,.0f}. The centred version's own bias
(PKR {h['centered7_trend_bias']:,.0f} at 7 days) comes from the six
promo outliers inflating every window that contains them. Centred
averages use future data and do not exist for the first/last 3 days
({h['centered7_edge_nan']} missing days; {h['centered12_monthly_edge_nan']}
missing months for 2x12): centred = analysis tool, never a live
signal.

## Lesson 04 - seasonal indices vs ground truth

Worst weekly index error PKR {h['weekly_index_max_abs_error']:,.0f}
on a Saturday index of +62,000 planted /
{h['saturday_index_recovered']:,.0f} recovered - the gap is mostly
the six planted Saturday promos leaking into the classical mean
(Lesson 08 fixes exactly this). Normalisation matters: additive
indices must sum to 0 and multiplicative to mean 1, or the seasonal
component silently steals level from the trend.

## Lesson 05 - detrending & deseasonalising

Weekday mean range collapses from PKR
{h['weekday_mean_range_raw']:,.0f} raw to PKR
{h['weekday_mean_range_deseasonalised']:,.0f} deseasonalised.
Seasonality explains {h['variance_explained_by_seasonal_pct']:.1f}%
of daily variance; trend + seasonality together
{h['variance_explained_by_trend_seasonal_pct']:.1f}%. Deseasonalise
before comparing periods; detrend before estimating seasonality -
doing them in the wrong order contaminates both.

## Lesson 06 - residual diagnostics

Daily residual ACF: lag 1 = {h['acf_daily_lag1']:.3f}, lag 7 =
{h['acf_daily_lag7']:.3f} (outliers removed: {h['acf_daily_clean_lag1']:.3f}
and {h['acf_daily_clean_lag7']:.3f}). Ljung-Box (hand-rolled,
cross-checked against statsmodels to 4+ decimals): daily lag 14
Q = {lb['daily_lag14']['q']:.1f}, p = {lb['daily_lag14']['p_value']:.2e} -
a hard rejection. But the planted noise itself is white by
construction: its lag-1 ACF is {h['acf_planted_noise_lag1']:.3f} and
Ljung-Box lag 14 p = {h['ljung_box_planted_noise_lag14']['p_value']:.2f}.
The rejection is manufactured by the decomposition: the centred-MA
trend shares each day's noise with neighbouring residuals, inducing
negative lag-1 autocorrelation (monthly lag-12 ACF
{h['acf_monthly_lag12']:.3f} is the same artefact). Lesson: run
diagnostics, but know your filter's fingerprint before blaming the
data - and never quote classical-residual LB p-values as if the
residuals were raw observations. What diagnostics do find cleanly:
the six largest residuals are exactly the six planted promo days.
Skew {h['daily_residual_skew']:.2f}, excess kurtosis
{h['daily_residual_excess_kurtosis']:.2f}: fat right tail = promos,
not a broken model.

## Lesson 07 - seasonal-naive baseline

56-day holdout MAPE: seasonal naive
{h['snaive_daily']['mape_pct']:.2f}%, last-value naive
{h['naive_daily']['mape_pct']:.2f}%, 28-day mean
{h['mean_daily']['mape_pct']:.2f}%. Monthly 12-month holdout:
seasonal naive {h['snaive_monthly']['mape_pct']:.2f}% MAPE. Any
model that cannot beat seasonal naive on a seasonal series is
decoration.

## Lesson 08 - STL robust decomposition

statsmodels STL (period 7, robust=True) - real STL, not a
re-implementation. Saturday index: classical error PKR
{h['classical_saturday_error']:,.0f} vs STL error PKR
{h['stl_saturday_error']:,.0f}; worst weekly index error STL PKR
{h['stl_weekly_max_abs_error']:,.0f} vs classical PKR
{h['weekly_index_max_abs_error']:,.0f}. Robust weights stop the six
promo Saturdays from inflating every Saturday. STL also estimates
the trend at the edges (MAE PKR {h['stl_trend_edge_mae']:,.0f} on
first/last 3 days vs planted) where classical leaves blanks - at
the price of edge estimates that revise as new data arrives.

## Lesson 09 - decomposition-based forecast

Train-only decomposition, linear trend on the last 365
deseasonalised days, add indices back: 56-day MAPE
{h['decomp_forecast_daily']['mape_pct']:.2f}% vs seasonal naive
{h['snaive_daily']['mape_pct']:.2f}%. Monthly (log-linear trend x
factors): {h['decomp_forecast_monthly']['mape_pct']:.2f}% vs
seasonal naive {h['snaive_monthly']['mape_pct']:.2f}%. The win comes
from the trend term seasonal naive lacks; the seasonal shape is the
same information in both.

## Lesson 10 - common traps, measured

- **Leakage.** Seasonal indices estimated on the FULL series, then
  "backtested", flatter MAPE by
  {h['leakage_mape_honest'] - h['leakage_mape_leaky']:.3f} points
  ({h['leakage_mape_leaky']:.3f}% leaky vs
  {h['leakage_mape_honest']:.3f}% honest over
  {h['leakage_origins']} rolling origins). Small here because 3
  years of indices barely move; on short series or shifting
  seasonality it is the whole result. Re-estimate inside every
  backtest fold.
- **Edge effects.** Centred trend is missing
  {h['centered7_edge_nan']} daily / {h['centered12_monthly_edge_nan']}
  monthly points; substituting trailing MA at the last day errs by
  PKR {h['edge_trailing7_last_day_error']:,.0f} vs planted trend.
  The most decision-relevant point (today) is exactly where
  classical decomposition is blind.
- **Additive vs multiplicative.** On the growing monthly series the
  additive model's residual std grows in PKR terms from
  {h['monthly_additive_resid_std_early_pkr']:,.0f} to
  {h['monthly_additive_resid_std_late_pkr']:,.0f} between halves,
  while the multiplicative residual factor std is flat
  ({h['monthly_mult_resid_std_early_pct']:.2f}% ->
  {h['monthly_mult_resid_std_late_pct']:.2f}%). Honest caveat: the
  additive residual CV actually falls slightly
  ({h['monthly_additive_resid_cv_early_pct']:.2f}% ->
  {h['monthly_additive_resid_cv_late_pct']:.2f}%) because noise, not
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
"""


def make_pdf(h):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        str(OUT / "decomposition_guide.pdf"), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
        title="Mini #40 Decomposition Guide (SAMPLE)",
        author="Muhammad Hashir")
    story = [Paragraph("Time-Series Decomposition &amp; Seasonality "
                       "Pack - Guide (Mini #40)", styles["Title"]),
             Paragraph("SAMPLE data only: Cedar Counter is fictional, "
                       "with planted trend/seasonality/noise so every "
                       "method is scored against ground truth.",
                       styles["BodyText"]), Spacer(1, 6)]
    table = Table([
        ["Measure", "Value"],
        ["Daily rows", f"{h['daily_rows']:,}"],
        ["Monthly rows", f"{h['monthly_rows']}"],
        ["Worst weekly index error (PKR)",
         f"{h['weekly_index_max_abs_error']:,.0f}"],
        ["Worst monthly index error (factor)",
         f"{h['monthly_index_max_abs_error']:.4f}"],
        ["Decomp forecast MAPE daily",
         f"{h['decomp_forecast_daily']['mape_pct']:.2f}%"],
        ["Seasonal-naive MAPE daily",
         f"{h['snaive_daily']['mape_pct']:.2f}%"],
        ["Decomp forecast MAPE monthly",
         f"{h['decomp_forecast_monthly']['mape_pct']:.2f}%"],
        ["Seasonal-naive MAPE monthly",
         f"{h['snaive_monthly']['mape_pct']:.2f}%"],
    ], colWidths=[95 * mm, 60 * mm])
    table.setStyle([("GRID", (0, 0), (-1, -1), 0.4, "#999999"),
                    ("BACKGROUND", (0, 0), (-1, 0), "#e8eef7"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")])
    story += [table, Spacer(1, 8)]
    for line in guide_text(h).splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            story.append(Paragraph(line[3:].replace("&", "&amp;"),
                                   styles["Heading2"]))
        elif line.strip():
            text = line.replace("**", "").replace("&", "&amp;")
            story.append(Paragraph(text, styles["BodyText"]))
    story.append(PageBreak())
    for chart in ("chart_daily_decomposition.png",
                  "chart_seasonal_indices_acf.png",
                  "chart_forecast_holdout.png"):
        story.append(Image(str(OUT / chart), width=170 * mm,
                           height=140 * mm))
        story.append(Spacer(1, 6))
    doc.build(story)


def write_docs(h, lesson_meta):
    lb = h["ljung_box"]
    lesson_lines = "\n".join(
        f"{i}. **{title}** - {concept} "
        f"({lesson_meta[name][1]:,} rows out)."
        for i, (name, title, q, concept) in enumerate(LESSONS, 1))
    readme = f"""# Mini #40 - Python Time-Series Decomposition & Seasonality Pack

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

"Given {h['daily_rows']:,} days of daily revenue
({h['daily_range'][0]} to {h['daily_range'][1]}) and
{h['monthly_rows']} months of monthly revenue
({h['monthly_range'][0]} to {h['monthly_range'][1]}) for one
fictional store, can classical decomposition, STL and a
decomposition forecast recover the planted weekly/monthly
seasonality, leave clean residuals, and beat a seasonal-naive
baseline out of sample - with every number verified against the
planted truth?"

## Headline numbers (verified, SAMPLE data)

| Measure | Value |
|---|---|
| Daily series | {h['daily_rows']:,} days, total PKR {h['daily_total_revenue_pkr']:,}, mean PKR {h['daily_mean_revenue_pkr']:,.0f}/day |
| Monthly series | {h['monthly_rows']} months, total PKR {h['monthly_total_revenue_pkr']:,} |
| Weekly seasonal index recovery | worst error PKR {h['weekly_index_max_abs_error']:,.0f} (Saturday planted +62,000, recovered {h['saturday_index_recovered']:,.0f}) |
| Monthly seasonal factor recovery | worst error {h['monthly_index_max_abs_error']:.4f} (December planted {h['december_index_planted']:.3f}, recovered {h['december_index_recovered']:.3f}) |
| Daily residual std | PKR {h['daily_residual_std']:,.0f} ({h['daily_residual_std_no_outliers']:,.0f} without the 6 planted promo outliers; planted noise sigma 9,000) |
| Centred vs trailing trend | 28-day MAE vs planted trend PKR {h['centered28_trend_mae']:,.0f} centred vs {h['trailing28_trend_mae']:,.0f} trailing (trailing bias PKR {h['trailing28_trend_bias']:,.0f}); at 7 days noise hides the lag |
| Variance explained | seasonality {h['variance_explained_by_seasonal_pct']:.1f}%, trend+seasonality {h['variance_explained_by_trend_seasonal_pct']:.1f}% of daily variance |
| Residual ACF / Ljung-Box | daily lag-1 ACF {h['acf_daily_lag1']:.3f}, LB lag-14 rejects - but planted noise is white (p {h['ljung_box_planted_noise_lag14']['p_value']:.2f}): the centred-MA filter manufactures the autocorrelation |
| STL vs classical (Saturday index error) | STL PKR {h['stl_saturday_error']:,.0f} vs classical PKR {h['classical_saturday_error']:,.0f} - robust weights resist the promo Saturdays |
| 56-day forecast MAPE | decomposition {h['decomp_forecast_daily']['mape_pct']:.2f}% vs seasonal naive {h['snaive_daily']['mape_pct']:.2f}% |
| 12-month forecast MAPE | decomposition {h['decomp_forecast_monthly']['mape_pct']:.2f}% vs seasonal naive {h['snaive_monthly']['mape_pct']:.2f}% |
| Leakage trap | full-series indices flatter backtest MAPE by {h['leakage_mape_honest'] - h['leakage_mape_leaky']:.3f} points ({h['leakage_mape_leaky']:.3f}% leaky vs {h['leakage_mape_honest']:.3f}% honest, {h['leakage_origins']} origins) |
| Edge effects | centred trend missing {h['centered7_edge_nan']} daily / {h['centered12_monthly_edge_nan']} monthly points; trailing substitute errs PKR {h['edge_trailing7_last_day_error']:,.0f} on the last day |

## The 10 lessons

Each lesson writes `outputs/<lesson>.csv`; `src/checks.py`
recomputes every output independently (pure-Python loops, no shared
decomposition code) and scores recovered components against the
planted ground truth in `data/raw/ground_truth_SAMPLE.csv`.

{lesson_lines}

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
  (measured lag-1 ACF {h['acf_daily_lag1']:.3f} against planted-white
  noise). Ljung-Box on decomposition residuals diagnoses the
  filter as much as the data.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")

    documentation = f"""# Mini #40 - Documentation

SAMPLE data only (fictional Cedar Counter). Built 29 Dec 2026.
Local build; publishing is a separate step.

## Layout

- `src/generate_data.py` - deterministic SAMPLE generator (seed
  {gd.SEED}): {h['daily_rows']:,} daily rows planted additive
  (trend + weekly seasonal + N(0, 9,000) + six +65,000 Saturday
  promo outliers) and {h['monthly_rows']} monthly rows planted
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
"""
    (ROOT / "DOCUMENTATION.md").write_text(documentation,
                                           encoding="utf-8")

    data_readme = f"""# Data - Mini #40 (SAMPLE)

All data is fictional SAMPLE data for "Cedar Counter", generated
deterministically by `src/generate_data.py` (seed {gd.SEED}).
Never real client work. Regenerating reproduces identical files.
The SQLite database (`data/cedar_counter_SAMPLE.db`) is rebuilt
from these raw files by `src/build.py` and is gitignored.

| File | Rows | Notes |
|---|---|---|
| `raw/daily_revenue_SAMPLE.csv` | {h['daily_rows']:,} | one row per day, {h['daily_range'][0]} to {h['daily_range'][1]}, planted additive |
| `raw/monthly_revenue_SAMPLE.csv` | {h['monthly_rows']} | one row per month, {h['monthly_range'][0]} to {h['monthly_range'][1]}, planted multiplicative |
| `raw/ground_truth_SAMPLE.csv` | {h['daily_rows'] + h['monthly_rows']:,} | planted trend/seasonal/noise/outlier per period - the answer key the lessons are scored against |

Planted structure (the lessons depend on it):

- Daily: trend 420,000 + 140*t + 0.02*t^2 PKR; weekly seasonal
  Mon -38,000 ... Sat +62,000, Sun +16,000 (sums to 0); noise
  N(0, 9,000); six Saturday promo outliers +65,000 on
  {", ".join(h['planted_outlier_dates'])}; rounded to nearest 10.
- Monthly: trend 11,500,000 x 1.008^t PKR; seasonal factor mean 1,
  December peak ({h['december_index_planted']:.3f}), February trough;
  noise factor N(1, 0.015); x1.09 outliers 2023-06 and 2025-09;
  rounded to nearest 100.
"""
    (ROOT / "data" / "README.md").write_text(data_readme,
                                             encoding="utf-8")

    cheatsheet = """# Decomposition & seasonality cheat sheet (Mini #40, SAMPLE)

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
"""
    (DOCS / "decomposition-cheatsheet.md").write_text(
        cheatsheet, encoding="utf-8")

    (ROOT / "requirements.txt").write_text(
        "numpy==1.26.4\nmatplotlib==3.6.3\nopenpyxl==3.1.2\n"
        "reportlab==5.0.1\nstatsmodels==0.15.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
