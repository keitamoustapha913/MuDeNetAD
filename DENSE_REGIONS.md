# Do several moderately unusual cells justify an alarm?

The [connected outline experiment](DENSE_COMPATIBILITY.md) could only act when one pixel exceeded the healthy peak. It still missed 52 of 83 logical breakfast-box defects completely. We kept the position model fixed and changed how the detector assesses a region.

We measured the 99th, 99.5th and 99.9th percentiles of healthy validation scores. For each choice we grouped neighboring grid cells above the percentile and added up how far their scores exceeded it. Only regions with a sum larger than the largest healthy validation sum triggered an alert. The experiment groups cells before resizing, so the change also affects the outlines. We explored the percentile choices on breakfast boxes during development.

## All five collections

The table uses the same 99th percentile throughout. Scores are percentages for seeds 42 and 7. The [complete data](dense_regions_results.txt) include all three settings, split summaries, and annotation, overlap and prediction counts for every alert.

| Product | Logical Dice | Structural Dice | Combined Dice | Healthy alarms |
|---|---:|---:|---:|---:|
| Juice bottle | 20.36 / 24.75 | 1.20 / 1.51 | 18.03 / 21.97 | 3 / 1 |
| Breakfast box | 63.89 / 64.85 | 21.95 / 24.58 | 56.06 / 57.31 | 0 / 0 |
| Screw bag | 0.24 / 0.07 | 9.96 / 10.07 | 0.66 / 0.44 | 4 / 3 |
| Pushpins | 0.05 / 0.31 | 5.64 / 15.04 | 0.35 / 0.64 | 7 / 0 |
| Splicing connectors | 15.86 / 17.98 | 4.32 / 4.90 | 15.26 / 17.30 | 1 / 1 |

On breakfast boxes the position model with connected outline growth reached 58.21% / 59.00% logical Dice with overlap on 31 images each. Region scoring reached 38 / 41 of 83, with all 102 healthy boxes still clear. Even if every alerted photo had a perfect mask and all healthy false positives disappeared, logical Dice could only reach 72.77% / 73.72%. The detector must recognize additional failures.

## Can this replace an existing outline?

We compared each alert against the same [seed 42 full inspector](five_fresh_42.txt), including when the candidate used seed 7. At the 99th percentile the new outlines improved 10 and 12 logical breakfast photos but worsened 28 and 29. Replacing all alerted logical box predictions reduced the full inspector's 91.54% logical Dice to 88.75% / 88.79%. No 99th-percentile candidate at either seed recovered a photo with zero baseline overlap on any product.

Of the 30 product, seed and percentile configurations, only the six connector configurations could surpass the logical target by improving outlines on existing alerts alone. No structural or combined configuration could reach its target that way. These are optimistic limits. They assume the correct pixels are known on every alerted defective photo. We retained the main inspector.

## Verification

Run the following with the five product directories as arguments. The audit reconstructs missing predictions as empty masks, checks all 90 split summaries and reference counts, and measures the optimistic limits and effect of unconditional replacement.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m dense_regions "$@"
python -B -m dense_region_audit five_fresh_42.txt dense_regions_results.txt
python -B -m unittest tests.test_dense_regions tests.test_dense_growth tests.test_dense_compatibility
```
