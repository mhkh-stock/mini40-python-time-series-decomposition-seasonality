"""Deterministic SAMPLE data generator for Mini #40.

Cedar Counter is a fictional grocery store invented for this pack
(name checked unused across earlier projects). Two series are planted
with KNOWN components so every decomposition can be verified against
ground truth instead of merely looking plausible:

- Daily revenue 2024-01-01..2026-12-31 (1,096 days), ADDITIVE:
  trend (420,000 + 140*t + 0.02*t^2 PKR) + weekly seasonal
  (Mon..Sun, sums to 0, Saturday peak) + N(0, 9,000) noise, plus six
  planted Saturday promo outliers of +65,000 PKR. Rounded to the
  nearest 10 PKR.
- Monthly revenue 2022-01..2026-12 (60 months), MULTIPLICATIVE:
  trend 11.5M PKR growing 0.8%/month x monthly seasonal factor
  (mean 1, December peak) x N(1, 0.015) noise, plus two planted
  x1.09 outlier months. Rounded to the nearest 100 PKR.

Ground-truth components are written to data/raw/ground_truth_SAMPLE.csv
so checks.py can score recovered components against what was planted.
"""
import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SEED = 20261229
STORE = "Cedar Counter"

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Planted additive weekly seasonal (PKR), sums to exactly 0.
WEEKLY_SEASONAL = np.array(
    [-38000, -30000, -18000, -6000, 14000, 62000, 16000], dtype=float)
# Planted multiplicative monthly seasonal, normalised to mean exactly 1.
_MONTHLY_RAW = np.array([0.92, 0.90, 0.98, 1.00, 1.03, 1.06,
                         1.08, 1.07, 1.02, 1.01, 1.05, 1.18])
MONTHLY_SEASONAL = _MONTHLY_RAW / _MONTHLY_RAW.mean()
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

DAILY_START = date(2024, 1, 1)
DAILY_DAYS = 1096                      # 2024-01-01 .. 2026-12-31
OUTLIER_OFFSETS = [110, 243, 348, 586, 824, 1062]  # all Saturdays
OUTLIER_SIZE = 65000.0
MONTHLY_MONTHS = 60                    # 2022-01 .. 2026-12
MONTHLY_OUTLIERS = [17, 44]            # 2023-06, 2025-09 (x1.09)


def daily_series():
    rng = np.random.default_rng(SEED)
    t = np.arange(DAILY_DAYS, dtype=float)
    dates = [DAILY_START + timedelta(days=int(i)) for i in t]
    weekday = np.array([d.weekday() for d in dates])
    trend = 420000.0 + 140.0 * t + 0.02 * t ** 2
    seasonal = WEEKLY_SEASONAL[weekday]
    noise = rng.normal(0.0, 9000.0, DAILY_DAYS)
    outlier = np.zeros(DAILY_DAYS)
    outlier[OUTLIER_OFFSETS] = OUTLIER_SIZE
    assert all(dates[i].weekday() == 5 for i in OUTLIER_OFFSETS)
    exact = trend + seasonal + noise + outlier
    revenue = np.round(exact / 10.0) * 10.0
    return {"dates": dates, "t": t, "weekday": weekday, "trend": trend,
            "seasonal": seasonal, "noise": noise, "outlier": outlier,
            "revenue": revenue}


def monthly_series():
    rng = np.random.default_rng(SEED + 1)
    t = np.arange(MONTHLY_MONTHS, dtype=float)
    labels = [f"{2022 + i // 12:04d}-{i % 12 + 1:02d}"
              for i in range(MONTHLY_MONTHS)]
    month = np.arange(MONTHLY_MONTHS) % 12
    trend = 11_500_000.0 * 1.008 ** t
    seasonal = MONTHLY_SEASONAL[month]
    noise_factor = rng.normal(1.0, 0.015, MONTHLY_MONTHS)
    outlier_factor = np.ones(MONTHLY_MONTHS)
    outlier_factor[MONTHLY_OUTLIERS] = 1.09
    exact = trend * seasonal * noise_factor * outlier_factor
    revenue = np.round(exact / 100.0) * 100.0
    return {"labels": labels, "t": t, "month": month, "trend": trend,
            "seasonal": seasonal, "noise_factor": noise_factor,
            "outlier_factor": outlier_factor, "revenue": revenue}


def write_raw():
    RAW.mkdir(parents=True, exist_ok=True)
    d, m = daily_series(), monthly_series()
    with (RAW / "daily_revenue_SAMPLE.csv").open(
            "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "weekday", "revenue_pkr"])
        for i, dt in enumerate(d["dates"]):
            w.writerow([dt.isoformat(), WEEKDAY_NAMES[d["weekday"][i]],
                        int(d["revenue"][i])])
    with (RAW / "monthly_revenue_SAMPLE.csv").open(
            "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["month", "month_name", "revenue_pkr"])
        for i, lab in enumerate(m["labels"]):
            w.writerow([lab, MONTH_NAMES[m["month"][i]],
                        int(m["revenue"][i])])
    with (RAW / "ground_truth_SAMPLE.csv").open(
            "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "period", "planted_trend",
                    "planted_seasonal", "planted_noise",
                    "planted_outlier", "revenue_pkr"])
        for i, dt in enumerate(d["dates"]):
            w.writerow(["daily", dt.isoformat(), round(d["trend"][i], 2),
                        d["seasonal"][i], round(d["noise"][i], 2),
                        d["outlier"][i], int(d["revenue"][i])])
        for i, lab in enumerate(m["labels"]):
            w.writerow(["monthly", lab, round(m["trend"][i], 2),
                        round(m["seasonal"][i], 8),
                        round(m["noise_factor"][i], 8),
                        m["outlier_factor"][i], int(m["revenue"][i])])
    return d, m


if __name__ == "__main__":
    d, m = write_raw()
    print(f"daily {len(d['dates'])} rows, monthly {len(m['labels'])} rows")
