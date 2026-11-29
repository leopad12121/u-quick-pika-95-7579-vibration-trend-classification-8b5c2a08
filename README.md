# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leopad12121/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leopad12121/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A standard-library-only Python solver that classifies a vibration series and
estimates the change onset. Built for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

## What it does

`main.py` reads one JSON line `{"timestamps": [...], "values": [...]}` per
case from `MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"label": ..., "onset_time": ...}` per case to `MAKEFUN_OUTPUT_DIR`
(default `/output`). Labels: `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, `insufficient_data`.

## How it works

All decisions happen in log space on 2-day binned medians, which suppresses
the recurring operating levels, noise and glitches:

- **Floor / active separation** — inactive readings log a low floor cluster.
  The floor is the largest log gap whose lower cluster is tiny in absolute
  terms (≤0.25), accepted only when the low cluster is interleaved with the
  active readings, is tiny (≤0.15), or is widely spread (floor readings span
  0.02–0.2, a pre-change plateau is a stable level). Isolated dips and
  fortnight-window dips are removed as well.
- **Insufficient data (rules A/B)** — fewer than 15 active readings, or an
  active span under 14 days.
- **Spike** — the 3-reading running median's local maxima are tried as
  candidates (highest first): peak ≥1.4× the local pre-change level, ≥3
  readings above 1.25×, and a recovery to near the pre-change level for at
  least 7 days after the episode. A restart transient (1.3–1.5×, 2 readings)
  and a regime high (≤1.35×) fail the count and the peak.
- **Step vs rise** — a persistent departure is a rise when the fitted
  log-level slope is large and significant, or the level climbs from the
  first week to the last week of the post-change period (confirmed by a
  first-40%/last-40% comparison); otherwise it is a step on its plateau.
- **Onset** — step: first sustained crossing of the geometric midpoint
  baseline→plateau (midpoint of a long gap when the crossing is hidden by
  one). Rise: first bin clearing 25% above the pre-change level that stays
  clear. Spike: first reading where the running median clears 1.25×.
- **Confirmation** — ≥7 readings at/after onset spanning ≥14 days, and ≥6
  readings strictly before onset spanning ≥10 days. A departure seen only
  in the last 2–5 elevated readings (<7 days from the end) is rule C →
  `insufficient_data`.

## Validation

- Dev phase: **8/8** cases pass (label exact, onset within the scorer's
  ±4-day bracket tolerance), ~0.05 s per case.
- Synthetic stress: 216/225 (96%) over 5 seeds × 50 cases generated to mimic
  the dev data (two operating levels, lognormal noise, floor readings,
  gaps, restart transients, glitches, and all four insufficient-data modes).
  The only misses are slow-rise onsets where the early growth is hidden by
  a low regime; the label is correct in every one of them.
- A 30,000-reading case runs in ~0.24 s (cap 1.2 s, 1 CPU, 1024 MB).

## Run it

```sh
MAKEFUN_INPUT_DIR=./in MAKEFUN_OUTPUT_DIR=./out python3 main.py
```

Python 3.13, standard library only, no dependencies.
