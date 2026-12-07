# Exploratory data analysis

Snapshot: `2023-12-10 23:00:00+00:00` to `2026-12-07 15:00:00+00:00` (26,225 hourly rows). Source: Bundesnetzagentur | SMARD.de, module 410 (Germany actual total grid load), CC BY 4.0.

Every figure below is a SQL aggregation over the PostgreSQL warehouse built from that snapshot (`sql/`, rebuilt by `scripts/build_warehouse.py`).

- Mean demand: 53,253 MW
- Peak: 78,241 MW; trough: 32,413 MW
- Missing hourly timestamps (gaps in the index): 0
- Hours present in the index but with no demand value: 0

Missing hours are reported, not imputed, matching the project's data-validation policy.

## Demand over the collected period

![Demand overview](figures/demand_overview.png)

## Daily profile by day type

Weekday demand peaks around 63,547 MW; weekend peaks are lower (~52,244 MW) and public holidays track the weekend shape even when they fall on a weekday.

![Daily profile by day type](figures/daily_profile_by_daytype.png)

## Weekly pattern

![Weekly pattern](figures/weekly_pattern.png)

## Monthly pattern

![Monthly pattern](figures/monthly_pattern.png)

## Public holidays

Across 648 public-holiday hours mean demand is 44,223 MW against 53,482 MW on 25,577 ordinary hours — a 17% drop. Holidays are also the champion model's weakest slice; see [benchmark.md](benchmark.md).
