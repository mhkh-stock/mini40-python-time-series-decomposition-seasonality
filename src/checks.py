"""Independent verification for Mini #40 (SAMPLE data).

Raw CSVs + planted ground truth are re-read and every lesson output
is recomputed with plain Python loops - no numpy convolution, no
code shared with build.py's decomposition path - then compared row
by row. Recovered seasonal indices are scored against the planted
truth, reconstruction identities are asserted, ACF/Ljung-Box are
recomputed by hand (chi-square survival via the exact even-dof
series) and cross-checked against statsmodels, forecasts are
rebuilt from train data only, and the Lesson 10 traps are
re-measured. LICENSE identity, README/guide vs summary consistency,
workbook readback and artefact presence are asserted.

Exit 0 = pass. Run after src/build.py.
"""
import csv
import hashlib
import json
import math
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
CHECKS = 0
FAILURES = []


def check(cond, label):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILURES.append(label)
        print(f"FAIL: {label}")


def close(a, b, tol):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def num(v):
    return None if v == "" else float(v)


# ---------- independent decomposition (plain loops) ----------
def centered_ma_loop(y, period):
    n = len(y)
    trend = [None] * n
    half = period // 2
    for t in range(half, n - half):
        if period % 2 == 1:
            window = y[t - half:t + half + 1]
            trend[t] = sum(window) / period
        else:
            window = y[t - half:t + half + 1]
            trend[t] = (0.5 * window[0] + sum(window[1:-1])
                        + 0.5 * window[-1]) / period
    return trend


def decompose_loop(y, period, model):
    n = len(y)
    trend = centered_ma_loop(y, period)
    detrended = [None if trend[t] is None else
                 (y[t] - trend[t] if model == "additive"
                  else y[t] / trend[t]) for t in range(n)]
    indices = []
    for p in range(period):
        vals = [detrended[t] for t in range(n)
                if t % period == p and detrended[t] is not None]
        indices.append(sum(vals) / len(vals))
    if model == "additive":
        m = sum(indices) / period
        indices = [v - m for v in indices]
    else:
        m = sum(indices) / period
        indices = [v / m for v in indices]
    seasonal = [indices[t % period] for t in range(n)]
    residual = [None if trend[t] is None else
                (y[t] - trend[t] - seasonal[t] if model == "additive"
                 else y[t] / (trend[t] * seasonal[t]))
                for t in range(n)]
    return trend, seasonal, residual, indices


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    m = mean(xs)
    return math.sqrt(sum((v - m) ** 2 for v in xs) / (len(xs) - 1))


def acf_loop(x, max_lag):
    n = len(x)
    m = mean(x)
    denom = sum((v - m) ** 2 for v in x)
    return [sum((x[t] - m) * (x[t - k] - m)
                for t in range(k, n)) / denom
            for k in range(1, max_lag + 1)]


def chi2_sf_even(x, dof):
    """Chi-square survival independent of common.py's incomplete
    gamma: exact Poisson series for even dof; erfc recurrence
    Q(a+1,x) = Q(a,x) + x^a e^-x / Gamma(a+1) for odd dof."""
    lam = x / 2.0
    if dof % 2 == 0:
        return math.exp(-lam) * sum(lam ** k / math.factorial(k)
                                     for k in range(dof // 2))
    q = math.erfc(math.sqrt(lam))          # Q(1/2, lam)
    a = 0.5
    while a < dof / 2.0:
        q += lam ** a * math.exp(-lam) / math.gamma(a + 1.0)
        a += 1.0
    return q


def ljung_box_loop(x, lags):
    n = len(x)
    r = acf_loop(x, lags)
    q = n * (n + 2) * sum(r[k] ** 2 / (n - k - 1)
                          for k in range(lags))
    return q, chi2_sf_even(q, lags)


def linfit(xs, ys):
    mx, my = mean(xs), mean(ys)
    slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
             / sum((x - mx) ** 2 for x in xs))
    return slope, my - slope * mx


def metrics(actual, forecast):
    errs = [a - f for a, f in zip(actual, forecast)]
    return {"mae": mean([abs(e) for e in errs]),
            "rmse": math.sqrt(mean([e ** 2 for e in errs])),
            "mape_pct": mean([abs(e / a)
                              for e, a in zip(errs, actual)]) * 100,
            "bias": mean(errs)}


def decomp_forecast_daily_loop(train, horizon, indices_override=None):
    _, seasonal, _, indices = decompose_loop(train, 7, "additive")
    if indices_override is not None:
        indices = indices_override
        seasonal = [indices[t % 7] for t in range(len(train))]
    deseason = [train[t] - seasonal[t] for t in range(len(train))]
    slope, intercept = linfit(
        list(range(len(train) - 365, len(train))), deseason[-365:])
    return [intercept + slope * (len(train) + h)
            + indices[(len(train) + h) % 7] for h in range(horizon)]


def main():
    summary = json.loads((OUT / "summary.json").read_text(
        encoding="utf-8"))
    h = summary["headline"]

    # ---- artefacts + LICENSE ----
    for rel in ["README.md", "DOCUMENTATION.md", "LICENSE",
                "requirements.txt", "data/README.md",
                "docs/decomposition-cheatsheet.md",
                "outputs/summary.json",
                "outputs/decomposition_guide.md",
                "outputs/decomposition_guide.pdf",
                "outputs/decomposition_workbook.xlsx",
                "outputs/chart_daily_decomposition.png",
                "outputs/chart_seasonal_indices_acf.png",
                "outputs/chart_forecast_holdout.png"]:
        check((ROOT / rel).exists() and (ROOT / rel).stat().st_size > 0,
              f"artefact {rel}")
    canonical = (ROOT.parent.parent.parent.parent / "LICENSE-all-rights-"
                 "reserved.txt")
    lic = (ROOT / "LICENSE").read_bytes()
    check(len(lic) == 270, "LICENSE 270 bytes")
    if canonical.exists():
        check(lic == canonical.read_bytes(),
              "LICENSE identical to canonical")
    check(hashlib.sha1(b"blob 270\0" + lic).hexdigest()
          .startswith("c21c637a"), "LICENSE blob SHA c21c637a")
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for pin in ["numpy==1.26.4", "matplotlib==3.6.3",
                "openpyxl==3.1.2", "reportlab==5.0.1",
                "statsmodels==0.15.0"]:
        check(pin in req, f"requirements pin {pin}")
    for png in ["chart_daily_decomposition.png",
                "chart_seasonal_indices_acf.png",
                "chart_forecast_holdout.png"]:
        data = (OUT / png).read_bytes()
        check(data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 20000,
              f"{png} is a real PNG")
    check((OUT / "decomposition_guide.pdf").read_bytes()[:5]
          == b"%PDF-", "guide PDF header")

    # ---- raw data + ground truth ----
    dhead, drows = read_csv(RAW / "daily_revenue_SAMPLE.csv")
    mhead, mrows = read_csv(RAW / "monthly_revenue_SAMPLE.csv")
    ghead, grows = read_csv(RAW / "ground_truth_SAMPLE.csv")
    check(dhead == ["date", "weekday", "revenue_pkr"], "daily header")
    check(len(drows) == 1096 and len(mrows) == 60
          and len(grows) == 1156, "raw row counts")
    dates = [r[0] for r in drows]
    y = [float(r[2]) for r in drows]
    labels = [r[0] for r in mrows]
    ym = [float(r[2]) for r in mrows]
    check(dates[0] == "2024-01-01" and dates[-1] == "2026-12-31",
          "daily range")
    check(labels[0] == "2022-01" and labels[-1] == "2026-12",
          "monthly range")
    start = date(2024, 1, 1)
    check(all(dates[i] == (start + timedelta(days=i)).isoformat()
              for i in range(len(dates))), "daily dates contiguous")
    wd_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    check(all(drows[i][1] == wd_names[(start + timedelta(days=i))
                                      .weekday()]
              for i in range(len(dates))), "weekday labels correct")
    check(all(v % 10 == 0 for v in y), "daily revenue multiples of 10")
    check(all(v % 100 == 0 for v in ym),
          "monthly revenue multiples of 100")
    gd_rows = [r for r in grows if r[0] == "daily"]
    gm_rows = [r for r in grows if r[0] == "monthly"]
    check(len(gd_rows) == 1096 and len(gm_rows) == 60,
          "ground truth split")
    planted_trend = [float(r[2]) for r in gd_rows]
    planted_seasonal = [float(r[3]) for r in gd_rows]
    planted_noise = [float(r[4]) for r in gd_rows]
    planted_outlier = [float(r[5]) for r in gd_rows]
    for i in range(len(y)):
        recon = (planted_trend[i] + planted_seasonal[i]
                 + planted_noise[i] + planted_outlier[i])
        check(abs(recon - y[i]) <= 5.01,
              f"planted daily reconstruction {dates[i]}")
    for i in range(len(ym)):
        recon = (float(gm_rows[i][2]) * float(gm_rows[i][3])
                 * float(gm_rows[i][4]) * float(gm_rows[i][5]))
        check(abs(recon - ym[i]) <= 51.0,  # rounding to 100 + ground-truth rounding
              f"planted monthly reconstruction {labels[i]}")
    weekly_planted = [planted_seasonal[p] for p in range(7)]
    check(abs(sum(weekly_planted)) < 1e-9,
          "planted weekly indices sum to 0")
    monthly_planted = [float(gm_rows[p][3]) for p in range(12)]
    check(close(mean(monthly_planted), 1.0, 1e-6),
          "planted monthly factors mean 1")
    outlier_idx = [i for i, v in enumerate(planted_outlier) if v > 0]
    check(len(outlier_idx) == 6, "six planted daily outliers")
    check(all((start + timedelta(days=i)).weekday() == 5
              for i in outlier_idx), "daily outliers all Saturdays")
    check(h["planted_outlier_dates"]
          == sorted(dates[i] for i in outlier_idx),
          "summary outlier dates")
    check(h["daily_total_revenue_pkr"] == int(sum(y)),
          "summary daily total")
    check(h["monthly_total_revenue_pkr"] == int(sum(ym)),
          "summary monthly total")

    # ---- Lesson 01/02: decomposition row by row ----
    trend, seasonal, residual, indices = decompose_loop(
        y, 7, "additive")
    check(abs(sum(indices)) < 1e-6, "recovered weekly indices sum 0")
    head, rows = read_csv(
        OUT / "lesson_01_classical_additive.csv")
    check(len(rows) == 1096, "lesson01 rows")
    for i, r in enumerate(rows):
        ok = (r[0] == dates[i] and float(r[2]) == y[i]
              and close(num(r[3]), trend[i], 0.011)
              and close(num(r[4]), seasonal[i], 0.011)
              and close(num(r[5]), residual[i], 0.011)
              and close(num(r[7]), planted_trend[i], 0.011)
              and close(num(r[8]), planted_seasonal[i], 0.011))
        if trend[i] is not None:
            ok = ok and close(num(r[6]), y[i], 0.011)
        check(ok, f"lesson01 row {dates[i]}")
    check(sum(1 for v in trend if v is None) == 6,
          "centred7 edge NaN count 6")
    resid_vals = [v for v in residual if v is not None]
    check(close(std(resid_vals), h["daily_residual_std"], 0.01),
          "summary daily residual std")
    resid_clean = [residual[i] for i in range(len(y))
                   if residual[i] is not None
                   and planted_outlier[i] == 0]
    check(close(std(resid_clean),
                h["daily_residual_std_no_outliers"], 0.01),
          "summary residual std no outliers")
    check(std(resid_clean) < 9000,
          "residual std understates planted sigma (filter absorbs)")

    mtrend, mseasonal, mresidual, mindices = decompose_loop(
        ym, 12, "multiplicative")
    check(close(mean(mindices), 1.0, 1e-9),
          "recovered monthly factors mean 1")
    head, rows = read_csv(OUT / "lesson_02_multiplicative.csv")
    check(len(rows) == 60, "lesson02 rows")
    for i, r in enumerate(rows):
        ok = (r[0] == labels[i] and float(r[2]) == ym[i]
              and close(num(r[3]), mtrend[i], 0.011)
              and close(num(r[4]), mseasonal[i], 1e-6)
              and close(num(r[5]), mresidual[i], 1e-6))
        if mtrend[i] is not None:
            ok = ok and close(num(r[6]), ym[i], 0.011)
        check(ok, f"lesson02 row {labels[i]}")
    check(sum(1 for v in mtrend if v is None) == 12,
          "2x12 edge NaN count 12")

    # ---- Lesson 03: centred vs trailing ----
    head, rows = read_csv(
        OUT / "lesson_03_centered_moving_average.csv")
    check(len(rows) == 1096, "lesson03 rows")
    for i in list(range(0, 1096, 37)) + [0, 2, 3, 1092, 1095]:
        r = rows[i]
        trail7 = mean(y[i - 6:i + 1]) if i >= 6 else None
        cent28 = None
        if 14 <= i < 1096 - 14:
            w = y[i - 14:i + 15]
            cent28 = (0.5 * w[0] + sum(w[1:-1]) + 0.5 * w[-1]) / 28
        check(close(num(r[2]), trail7, 0.011)
              and close(num(r[3]), trend[i], 0.011)
              and close(num(r[5]), cent28, 0.011),
              f"lesson03 sampled row {dates[i]}")
    trail7_all = [mean(y[i - 6:i + 1]) if i >= 6 else None
                  for i in range(len(y))]
    trail28_all = [mean(y[i - 27:i + 1]) if i >= 27 else None
                   for i in range(len(y))]
    cent28_all = centered_ma_loop(y, 28)

    def mae_bias(est):
        pairs = [(est[i], planted_trend[i]) for i in range(len(y))
                 if est[i] is not None]
        return (mean([abs(a - b) for a, b in pairs]),
                mean([a - b for a, b in pairs]))

    for name, est in [("trailing7", trail7_all),
                      ("centered7", trend),
                      ("trailing28", trail28_all),
                      ("centered28", cent28_all)]:
        mae, bias = mae_bias(est)
        check(close(mae, h[f"{name}_trend_mae"], 0.01)
              and close(bias, h[f"{name}_trend_bias"], 0.01),
              f"summary {name} trend MAE/bias")
    check(h["trailing28_trend_bias"] < -1000,
          "trailing28 lag bias material")
    check(h["centered28_trend_mae"] < h["trailing28_trend_mae"],
          "centred28 beats trailing28 vs planted trend")

    # ---- Lesson 04: indices vs planted ----
    head, rows = read_csv(OUT / "lesson_04_seasonal_indices.csv")
    check(len(rows) == 19, "lesson04 rows")
    for p in range(7):
        r = rows[p]
        check(close(float(r[2]), indices[p], 0.011)
              and close(float(r[3]), weekly_planted[p], 1e-9)
              and close(float(r[4]),
                        indices[p] - weekly_planted[p], 0.011),
              f"lesson04 weekly {wd_names[p]}")
    for p in range(12):
        r = rows[7 + p]
        check(close(float(r[2]), mindices[p], 1e-6)
              and close(float(r[3]), monthly_planted[p], 1e-6),
              f"lesson04 monthly phase {p}")
    check(h["weekly_index_max_abs_error"] < 4000,
          "weekly index recovery within PKR 4,000")
    check(h["monthly_index_max_abs_error"] < 0.04,
          "monthly index recovery within 0.04")
    check(indices[5] > weekly_planted[5],
          "Saturday index inflated by promo outliers (classical)")
    check(close(h["saturday_index_recovered"], indices[5], 0.01),
          "summary Saturday index")
    check(close(h["december_index_recovered"], mindices[11], 1e-4),
          "summary December factor")

    # ---- Lesson 05 ----
    head, rows = read_csv(
        OUT / "lesson_05_detrend_deseasonalise.csv")
    check(len(rows) == 1096, "lesson05 rows")
    for i in range(0, 1096, 53):
        r = rows[i]
        check(close(num(r[3]), y[i] - seasonal[i], 0.011),
              f"lesson05 deseasonalised {dates[i]}")
    deseason = [y[i] - seasonal[i] for i in range(len(y))]
    wd_raw = [mean([y[i] for i in range(len(y)) if i % 7 == p])
              for p in range(7)]
    wd_des = [mean([deseason[i] for i in range(len(y)) if i % 7 == p])
              for p in range(7)]
    check(close(max(wd_raw) - min(wd_raw),
                h["weekday_mean_range_raw"], 0.01),
          "weekday range raw")
    check(close(max(wd_des) - min(wd_des),
                h["weekday_mean_range_deseasonalised"], 0.01),
          "weekday range deseasonalised")
    check(max(wd_des) - min(wd_des) < 5000,
          "deseasonalising collapses weekday range")
    ok_idx = [i for i in range(len(y)) if trend[i] is not None]
    var_raw = std([y[i] for i in ok_idx]) ** 2
    var_des = std([deseason[i] for i in ok_idx]) ** 2
    var_res = std(resid_vals) ** 2
    check(close(100 * (1 - var_des / var_raw),
                h["variance_explained_by_seasonal_pct"], 0.01),
          "variance explained seasonal")
    check(close(100 * (1 - var_res / var_raw),
                h["variance_explained_by_trend_seasonal_pct"], 0.01),
          "variance explained trend+seasonal")

    # ---- Lesson 06: diagnostics ----
    head, rows = read_csv(
        OUT / "lesson_06_residual_diagnostics.csv")
    check(len(rows) == 28, "lesson06 rows")
    acf_resid = acf_loop(resid_vals, 28)
    clean_series = [residual[i] for i in range(len(y))
                    if residual[i] is not None
                    and planted_outlier[i] == 0]
    acf_clean = acf_loop(clean_series, 28)
    mresid_vals = [v - 1.0 for v in mresidual if v is not None]
    acf_month = acf_loop(mresid_vals, 24)
    for lag in range(1, 29):
        r = rows[lag - 1]
        ok = (int(r[0]) == lag
              and close(float(r[1]), acf_resid[lag - 1], 1e-6)
              and close(float(r[2]), acf_clean[lag - 1], 1e-6))
        if lag <= 24:
            ok = ok and close(float(r[3]), acf_month[lag - 1], 1e-6)
        check(ok, f"lesson06 ACF lag {lag}")
    for name, series, lags in [
            ("daily", resid_vals, 7), ("daily", resid_vals, 14),
            ("daily", resid_vals, 28),
            ("daily_no_outliers", clean_series, 14),
            ("monthly", mresid_vals, 12),
            ("monthly", mresid_vals, 24)]:
        q, p = ljung_box_loop(series, lags)
        stored = h["ljung_box"][f"{name}_lag{lags}"]
        check(close(q, stored["q"], 0.001)
              and close(p, stored["p_value"],
                        max(1e-12, stored["p_value"] * 1e-6)),
              f"Ljung-Box {name} lag{lags} hand recompute")
    # statsmodels cross-check (library vs hand-rolled)
    import numpy as np
    from statsmodels.stats.diagnostic import acorr_ljungbox
    sm = acorr_ljungbox(np.array(resid_vals), lags=[7, 14, 28],
                        return_df=True)
    for lags in (7, 14, 28):
        stored = h["ljung_box_statsmodels_daily"][f"lag{lags}"]
        check(close(float(sm.loc[lags, "lb_stat"]), stored["q"],
                    0.001)
              and close(float(sm.loc[lags, "lb_pvalue"]),
                        stored["p_value"],
                        max(1e-15, stored["p_value"] * 1e-6)),
              f"Ljung-Box statsmodels lag{lags}")
        check(close(stored["q"],
                    h["ljung_box"][f"daily_lag{lags}"]["q"], 0.001),
              f"hand vs statsmodels Q lag{lags}")
    acf_noise = acf_loop(planted_noise, 14)
    check(close(acf_noise[0], h["acf_planted_noise_lag1"], 1e-4),
          "planted noise ACF lag1")
    qn, pn = ljung_box_loop(planted_noise, 14)
    # ground-truth noise is rounded to 2dp in the CSV, so allow
    # rounding-level slack vs the build's full-precision values
    check(close(qn, h["ljung_box_planted_noise_lag14"]["q"], 0.01)
          and close(pn, h["ljung_box_planted_noise_lag14"]["p_value"],
                    1e-4), "planted noise LB control")
    check(pn > 0.05, "planted noise is white (control passes)")
    check(h["ljung_box"]["daily_lag14"]["p_value"] < 0.001,
          "classical residuals reject white (filter artefact)")
    top6 = sorted(range(len(y)),
                  key=lambda i: -abs(residual[i] or 0))[:6]
    check(sorted(dates[i] for i in top6)
          == h["largest_residual_dates"]
          == h["planted_outlier_dates"],
          "six largest residuals are the planted promos")

    # ---- Lessons 07 + 09: baselines and forecasts ----
    train_d, hold_d = y[:-56], y[-56:]
    train_m, hold_m = ym[:-12], ym[-12:]
    snaive_d = [train_d[len(train_d) + hh
                        - 7 * math.ceil((hh + 1) / 7)]
                for hh in range(56)]
    snaive_m = [train_m[len(train_m) + hh - 12] for hh in range(12)]
    head, rows = read_csv(OUT / "lesson_07_seasonal_naive.csv")
    check(len(rows) == 68, "lesson07 rows")
    for hh in range(56):
        r = rows[hh]
        check(r[2] == dates[-56 + hh]
              and float(r[3]) == hold_d[hh]
              and close(num(r[4]), snaive_d[hh], 0.011),
              f"lesson07 daily step {hh + 1}")
    for hh in range(12):
        r = rows[56 + hh]
        check(r[2] == labels[-12 + hh]
              and close(num(r[4]), snaive_m[hh], 0.011),
              f"lesson07 monthly step {hh + 1}")
    for key, actual, fc in [
            ("snaive_daily", hold_d, snaive_d),
            ("naive_daily", hold_d, [train_d[-1]] * 56),
            ("mean_daily", hold_d, [mean(train_d[-28:])] * 56),
            ("snaive_monthly", hold_m, snaive_m),
            ("naive_monthly", hold_m, [train_m[-1]] * 12)]:
        m = metrics(actual, fc)
        check(all(close(m[k], h[key][k], 0.01) for k in m),
              f"summary metrics {key}")

    fc_d = decomp_forecast_daily_loop(train_d, 56)
    _, mseasonal_tr, _, mindices_tr = decompose_loop(
        train_m, 12, "multiplicative")
    deseason_m = [train_m[t] / mseasonal_tr[t]
                  for t in range(len(train_m))]
    slope, intercept = linfit(list(range(len(train_m))),
                              [math.log(v) for v in deseason_m])
    fc_m = [math.exp(intercept + slope * (len(train_m) + hh))
            * mindices_tr[(len(train_m) + hh) % 12]
            for hh in range(12)]
    head, rows = read_csv(
        OUT / "lesson_09_decomposition_forecast.csv")
    check(len(rows) == 68, "lesson09 rows")
    for hh in range(56):
        r = rows[hh]
        check(close(num(r[4]), fc_d[hh], 0.05)
              and close(num(r[5]), snaive_d[hh], 0.011)
              and close(num(r[6]), abs(hold_d[hh] - fc_d[hh]), 0.05),
              f"lesson09 daily step {hh + 1}")
    for hh in range(12):
        r = rows[56 + hh]
        check(close(num(r[4]), fc_m[hh], 0.05)
              and close(num(r[5]), snaive_m[hh], 0.011),
              f"lesson09 monthly step {hh + 1}")
    for key, actual, fc in [
            ("decomp_forecast_daily", hold_d, fc_d),
            ("decomp_forecast_monthly", hold_m, fc_m)]:
        m = metrics(actual, fc)
        check(all(close(m[k], h[key][k], 0.01) for k in m),
              f"summary metrics {key}")
    check(h["decomp_forecast_daily"]["mape_pct"]
          < h["snaive_daily"]["mape_pct"],
          "decomp forecast beats seasonal naive (daily)")
    check(h["decomp_forecast_monthly"]["mape_pct"]
          < h["snaive_monthly"]["mape_pct"],
          "decomp forecast beats seasonal naive (monthly)")

    # ---- Lesson 08: STL ----
    from statsmodels.tsa.seasonal import STL
    stl = STL(np.array(y), period=7, robust=True).fit()
    head, rows = read_csv(OUT / "lesson_08_stl_robust.csv")
    check(len(rows) == 1096, "lesson08 rows")
    for i in range(0, 1096, 41):
        r = rows[i]
        check(close(num(r[5]), float(stl.trend[i]), 0.011)
              and close(num(r[6]), float(stl.seasonal[i]), 0.011)
              and close(num(r[7]), float(stl.resid[i]), 0.011)
              and close(float(stl.trend[i] + stl.seasonal[i]
                              + stl.resid[i]), y[i], 0.01),
              f"lesson08 STL sampled {dates[i]}")
    stl_idx = [mean([float(stl.seasonal[i]) for i in range(len(y))
                     if i % 7 == p]) for p in range(7)]
    m_idx = mean(stl_idx)
    stl_idx = [v - m_idx for v in stl_idx]
    check(all(close(stl_idx[p], h["stl_weekly_indices"][p], 0.011)
              for p in range(7)), "STL weekly indices vs summary")
    check(abs(stl_idx[5] - weekly_planted[5])
          < abs(indices[5] - weekly_planted[5]),
          "STL Saturday index closer to planted than classical")
    check(all(int(rows[i][9]) == (1 if planted_outlier[i] > 0 else 0)
              for i in range(0, 1096, 97)),
          "lesson08 outlier flags")

    # ---- Lesson 10: traps re-measured ----
    leak_mapes, honest_mapes = [], []
    for origin in range(len(y) - 364, len(y) - 56 + 1, 28):
        tr, actual = y[:origin], y[origin:origin + 56]
        honest = decomp_forecast_daily_loop(tr, 56)
        leaky = decomp_forecast_daily_loop(
            tr, 56, indices_override=indices)
        honest_mapes.append(metrics(actual, honest)["mape_pct"])
        leak_mapes.append(metrics(actual, leaky)["mape_pct"])
    check(len(leak_mapes) == h["leakage_origins"],
          "leakage origins count")
    check(close(mean(leak_mapes), h["leakage_mape_leaky"], 0.001),
          "leakage leaky MAPE recompute")
    check(close(mean(honest_mapes), h["leakage_mape_honest"], 0.001),
          "leakage honest MAPE recompute")
    check(close(trail7_all[-1] - planted_trend[-1],
                h["edge_trailing7_last_day_error"], 0.01),
          "edge trailing error recompute")
    _, _, add_resid, _ = decompose_loop(ym, 12, "additive")
    early = [add_resid[i] for i in range(30)
             if add_resid[i] is not None]
    late = [add_resid[i] for i in range(30, 60)
            if add_resid[i] is not None]
    check(close(std(early),
                h["monthly_additive_resid_std_early_pkr"], 0.01)
          and close(std(late),
                    h["monthly_additive_resid_std_late_pkr"], 0.01),
          "additive monthly residual std halves")
    check(std(late) > std(early),
          "additive PKR residual spread grows with level")
    mult_early = [mresidual[i] - 1 for i in range(30)
                  if mresidual[i] is not None]
    mult_late = [mresidual[i] - 1 for i in range(30, 60)
                 if mresidual[i] is not None]
    check(close(std(mult_early) * 100,
                h["monthly_mult_resid_std_early_pct"], 0.001)
          and close(std(mult_late) * 100,
                    h["monthly_mult_resid_std_late_pct"], 0.001),
          "multiplicative residual std halves")
    head, rows = read_csv(OUT / "lesson_10_common_traps.csv")
    check(len(rows) >= 13, "lesson10 rows")
    check({r[0] for r in rows}
          == {"leakage", "edge_effects", "model_choice"},
          "lesson10 trap families")

    # ---- summary / README / guide consistency ----
    for name, meta in summary["lessons"].items():
        head, rows = read_csv(OUT / f"{name}.csv")
        check(head == meta["columns"] and len(rows) == meta["rows"],
              f"summary lesson meta {name}")
    check(summary["raw_row_counts"] == {
        "daily_revenue_SAMPLE.csv": 1096,
        "monthly_revenue_SAMPLE.csv": 60,
        "ground_truth_SAMPLE.csv": 1156}, "summary raw counts")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    guide = (OUT / "decomposition_guide.md").read_text(
        encoding="utf-8")
    for token in ["Cedar Counter", "SAMPLE",
                  f"{h['daily_total_revenue_pkr']:,}",
                  f"{h['decomp_forecast_daily']['mape_pct']:.2f}%",
                  f"{h['snaive_daily']['mape_pct']:.2f}%",
                  f"{h['weekly_index_max_abs_error']:,.0f}"]:
        check(token in readme, f"README contains {token!r}")
    for token in ["Cedar Counter",
                  f"{h['decomp_forecast_monthly']['mape_pct']:.2f}%",
                  "seasonal naive"]:
        check(token in guide, f"guide contains {token!r}")
    check("statsmodels" in readme and "STL" in readme,
          "README states STL source honestly")

    # ---- workbook + DB readback ----
    from openpyxl import load_workbook
    wb = load_workbook(OUT / "decomposition_workbook.xlsx",
                       read_only=True)
    check(wb.sheetnames == ["summary", "lessons",
                            "seasonal_indices", "diagnostics",
                            "forecast", "traps"],
          "workbook sheets")
    ws = wb["seasonal_indices"]
    check(ws.max_row == 20, "workbook seasonal_indices rows")
    ws = wb["forecast"]
    check(ws.max_row == 69, "workbook forecast rows")
    wb.close()
    db = ROOT / "data" / "cedar_counter_SAMPLE.db"
    check(db.exists(), "scratch DB exists")
    if db.exists():
        con = sqlite3.connect(db)
        counts = [con.execute(f"SELECT COUNT(*) FROM {t}")
                  .fetchone()[0]
                  for t in ("daily_revenue", "monthly_revenue")]
        check(counts == [1096, 60] == h["db_rows"], "DB row counts")
        val = con.execute(
            "SELECT revenue_pkr FROM daily_revenue WHERE date=?",
            (dates[500],)).fetchone()[0]
        check(val == y[500], "DB sample value")
        con.close()

    print(f"{CHECKS} checks, {len(FAILURES)} failures")
    if FAILURES:
        print("FAILED:", FAILURES[:20])
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
