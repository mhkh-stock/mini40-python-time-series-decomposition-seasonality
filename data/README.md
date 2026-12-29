# Data - Mini #40 (SAMPLE)

All data is fictional SAMPLE data for "Cedar Counter", generated
deterministically by `src/generate_data.py` (seed 20261229).
Never real client work. Regenerating reproduces identical files.
The SQLite database (`data/cedar_counter_SAMPLE.db`) is rebuilt
from these raw files by `src/build.py` and is gitignored.

| File | Rows | Notes |
|---|---|---|
| `raw/daily_revenue_SAMPLE.csv` | 1,096 | one row per day, 2024-01-01 to 2026-12-31, planted additive |
| `raw/monthly_revenue_SAMPLE.csv` | 60 | one row per month, 2022-01 to 2026-12, planted multiplicative |
| `raw/ground_truth_SAMPLE.csv` | 1,156 | planted trend/seasonal/noise/outlier per period - the answer key the lessons are scored against |

Planted structure (the lessons depend on it):

- Daily: trend 420,000 + 140*t + 0.02*t^2 PKR; weekly seasonal
  Mon -38,000 ... Sat +62,000, Sun +16,000 (sums to 0); noise
  N(0, 9,000); six Saturday promo outliers +65,000 on
  2024-04-20, 2024-08-31, 2024-12-14, 2025-08-09, 2026-04-04, 2026-11-28; rounded to nearest 10.
- Monthly: trend 11,500,000 x 1.008^t PKR; seasonal factor mean 1,
  December peak (1.151), February trough;
  noise factor N(1, 0.015); x1.09 outliers 2023-06 and 2025-09;
  rounded to nearest 100.
