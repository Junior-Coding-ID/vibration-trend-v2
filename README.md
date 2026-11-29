[![Bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Junior-Coding-ID/vibration-trend-v2/rank.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Junior-Coding-ID/vibration-trend-v2/reward.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation — v2 (challenger)

Deterministic Python 3.13 stdlib-only classifier for the
[Vibration Trend Classification and Onset Estimation](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty on make.fun. This is the v2 challenger to the submitted v1
(`vibration-trend-v1`); it was rebuilt from scratch after a blind
two-AI audit of v1 (Gemini blind-scored v1 47/100) and beats v1
measurably on a 49-case adversarial suite (47/49 vs v1's 12/49).

`main.py` reads one JSON line (`{"timestamps": [...], "values": [...]}`)
from each `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes
one JSON line (`{"label": ..., "onset_time": ...}`) per matching `.out`
file in `MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise` | `step_stable` | `spike_recovery` |
`no_change` | `insufficient_data`.

## Method (original design, written fresh)

1. **Adaptive floor split** — the largest bimodal gap of log values
   separates the near-zero floor from the active cluster (near-zero
   branch: lower median ≤ 0.25 and ratio ≥ 4×; high-scale branch:
   ratio ≥ 20×). A fuzzy-floor fallback (v1-style threshold) fires
   only when low readings are interleaved with actives, so a slow
   low-amplitude rise keeps its early readings.
2. **O(N) glitch rescue + cleaning** — isolated low glitches inside
   active stretches count as active timestamps; a 5-point local
   median/MAD filter removes single-reading spikes.
3. **Time-based smoothing** — a ±3.5-day time median (the level) and
   a ±3.5-day 80th percentile (preserves 3-day spikes and 3-day
   regime blocks that a median erases). All windows are in time,
   not in reading index, so sparse and dense zones are treated alike.
4. **Rules A/B** — fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
5. **Non-greedy spike hunt** — bumps are found on the P80 series
   with a base from the median smooth (the P80 is biased high under
   heavy-tail noise), then vetoed if the bump level recurs as a
   stable flat block elsewhere (a regime visit, not a spike), or if
   it is a restart transient (a real machine-off gap before the
   bump, an early peak, a fast decay). Onset by walk-back.
6. **Step vs rise** — the best split uses an adaptive window
   (`max(30 d, span/12)`, so a very slow rise is still detected).
   A rise needs a long transition with a fast-enough slope, or a
   post segment still climbing (with a drawdown veto against
   oscillations), and a total change ≥ 3× the pre-change slow
   variability (AR(1) wander scale). A step needs a global change
   (end level minus the split's pre level) ≥ 3× that wander scale,
   and a post level that persists to the end of the series.
7. **Onsets** — a rise uses an anchored L1 hinge (baseline from the
   first 15 days, rising Theil–Sen line after) or a forward-change
   trigger, chosen by a plateau check against pre-rise drift. A step
   uses the first time the smooth crosses pre + 40% of the change,
   walked back to the departure. Rule C runs on unsmoothed data
   with the actual trailing run length.

## Verification (measured, 29 Nov 2026)

- Kit dev scorer: **8/8 = 100/100** (same as v1).
- Adversarial suite T01–T30 (+TX1/TX2, 49 entries): **47/49**
  (v1: 12/49). Remaining: T10-1 (1 of 10 AR(1) seeds — T10 is 9/10,
  meeting the suite's ≥9/10 criterion) and TX2 (a 160-day 0.37%/day
  rise, documented as outside the envelope).
- Stress: **13/13** (v1's 10 extreme cases + 3 new audit cases:
  N=30,000 down-step, N=30,000 spike, N=30,000 heavy-tail flat).
  Worst case 0.50 s (< 1.2 s cap). Deterministic (2 runs
  byte-identical).
- Sandbox simulation (read-only copy, cwd=/, 2× run): **8/8 dev
  cases pass, byte-identical outputs**.
