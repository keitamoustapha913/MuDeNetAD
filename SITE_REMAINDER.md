# Separating foreign objects from familiar parts

The [previous check](SITE_DIRECTED.md) found missing pin sections but sometimes highlighted both a foreign object and a healthy pin next to it. It missed three foreign objects entirely. We used these test failures to guide development, so this is a retrospective experiment.

The new check learns a library of ordinary shapes and colors from 372 healthy photos. It compares unusual colors with the learned outline, then removes the expected part from crowded warnings. It also looks for bright material left over after excluding familiar parts and stationary tray edges. The largest response in 69 healthy validation photos helps set the alarm threshold. The thresholds, shape comparisons and order of checks still involve manual design. Earlier direction corrections and large warnings are preserved.

## Pushpin results

Each pair gives seeds 42 and 7. Pooled Dice includes healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 81 |
|---|---:|---:|---:|
| Previous | 59.48 / 59.66 | 66.66 / 67.99 | 3 / 3 |
| Unfamiliar colors | 63.57 / 63.45 | 70.61 / 70.35 | 2 / 2 |
| Fit a familiar outline | 68.96 / 68.84 | 73.46 / 73.20 | 2 / 2 |
| Separate neighboring parts | 78.56 / 78.48 | 77.04 / 76.79 | 2 / 2 |
| Check leftover material | 85.33 / 85.22 | 80.32 / 80.06 | 0 / 0 |

The new checks also cleared the single healthy alarm in each run. Refitting this stage from the same upstream models reproduced all four masks on every test photo in each run, or 2,480 pixel-for-pixel comparisons. We checked the recorded areas and overlaps for each mask.

## Standalone five-product replay

This comparison reuses earlier counts for the other four products. It is separate from the hybrid benchmark and still needs a fresh end-to-end evaluation.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 83.34 / 83.46 | 74.97 / 75.33 | 82.28 / 82.36 |
| Breakfast box | 85.10 / 83.71 | 86.20 / 85.82 | 85.44 / 84.28 |
| Screw bag | 93.62 / 93.58 | 51.73 / 51.45 | 92.85 / 92.82 |
| Pushpins | 92.00 / 92.00 | 85.33 / 85.22 | 91.90 / 91.90 |
| Splicing connectors | 93.12 / 93.12 | 69.14 / 68.11 | 92.32 / 92.18 |
| All five | 90.00 / 89.73 | 79.87 / 79.40 | 89.14 / 88.84 |

Both runs passed 12 of 15 targets. Mean structural Dice per damaged photo was 52.05% and 51.80%. The detector missed all marked pixels in 112 and 115 of 432 damaged photos.

To run the full comparison from the repository root with extracted dataset paths, use

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --remainder
python -m unittest tests.test_site_remainder tests.test_repeated_material tests.test_foreign_completion
```
