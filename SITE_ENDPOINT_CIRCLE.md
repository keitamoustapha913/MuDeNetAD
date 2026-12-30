# Does a better screw tip estimate improve defect outlines?

The [healthy tip experiment](SITE_ENDPOINT_SEARCH.md) supplied a starting point derived from a clear contour. An actual detector must find this point. We tested sensitivity to errors in that step, then compared proposed outlines using the detector's own points.

## Perturbing the starting point

We used the same 30 healthy validation bags and 60 tips. Local search examines nine rotations around the preferred direction. Full search combines the direction and endpoint scores at all 120 rotations. Its endpoint model trained with four unrelated directions in each nine-view example.

For each nonzero offset we moved the starting point forward, backward and to either side. Each row with an offset therefore measures 240 related trials on 60 tips. The target tip stayed fixed. Error is Euclidean distance in pixels. Pairs show seeds 42 and 7.

| Offset | Local mean error | Full mean error | Local within 18.94 px | Full within 18.94 px |
|---|---:|---:|---:|---:|
| None | 10.44 / 9.14 | 7.21 / 6.17 | 52 / 53 | 56 / 58 |
| 4.73 px | 27.16 / 22.52 | 16.26 / 11.57 | 185 / 191 | 214 / 222 |
| 9.47 px | 58.93 / 68.65 | 33.03 / 25.52 | 124 / 107 | 180 / 190 |

Full search reduced mean error in all six comparisons. At the larger offset, 60 and 50 trials still missed the reference by at least one scale unit. These controlled shifts do not simulate detection of an entirely different component.

## Repeating the comparison with detected starting points

We refit both endpoint models and the four-view selector for each seed. We used the same saved-in-memory detections for the competing reviews on all 60 validation and 341 test bags. The audit calls the endpoint review directly, before determining whether the full detector would accept its outline. It reads a defect mask only after a proposal is made.

Searching the entire circle introduced a bad proposal on bag 073 at seed 42. The detector's second head score was −2.31. Even the weakest second head in healthy validation scored 0.94. On bag 022 at seed 7 the earlier length estimate stopped at column 34, well beyond its starting point but 24 columns away from the typical short length. The previous review only reconsidered a collapsed or crossing measurement.

We made two changes based on these failures. The new review requires the second head score to reach the validation minimum (0.94 / 0.52). It remeasures a component if its length is farther from the nearest typical length than any healthy validation measurement (19 / 20 columns), or if its path crosses the other anchor. It retains the earlier requirement that only one component be ambiguous. These are engineered checks with thresholds estimated on normal data.

| Seed | Logical bag | Local proposal Dice | Full search alone | Full search with calibration | Final proposal pixels / annotation / overlap |
|---|---|---:|---:|---:|---|
| 42 | 022 | 73.21% | 73.21% | 73.21% | 1,968 / 2,687 / 1,704 |
| 42 | 037 | 66.29% | 66.29% | 66.29% | 2,054 / 2,728 / 1,585 |
| 42 | 073 | — | 1.06% | — | — |
| 7 | 022 | — | — | 71.97% | 1,968 / 2,687 / 1,675 |
| 7 | 037 | 61.50% | 75.55% | 75.55% | 2,024 / 2,728 / 1,795 |

A dash means no replacement. Applying the calibrated eligibility checks to local search produced the same three proposals as before. No method proposed a change on any healthy or physically damaged photo. The calibrated full search improved proposals only at seed 7. These are retrospective proposal results, and the five-product evaluation is pending.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_endpoint_circle_check .artifacts/cross/screw_bag
python -m normal_parts.site_set_completion_check --endpoint-circle "${roots[@]}"
python -m unittest tests.test_site_endpoint_circle tests.test_site_endpoint_search
```

The check prints predicted, annotated and overlapping pixel counts for local search, full search and calibrated full search in that order. The earlier five-product command with `--endpoint-search` remains available for comparison.

## Fresh verification on 341 screw bags

The screw bag stage of the full-circle run confirmed 92.285 / 92.327% pooled logical Dice and 81.357 / 82.608% mean logical Dice. The earlier local search reached 81.357 / 82.223% mean logical Dice. Both runs overlapped all 137 logical defects and 79 of 82 damaged bags and flagged none of the 122 healthy bags. Structural Dice remained 85.870 / 85.224%. Combined Dice was 92.157 / 92.186%. This confirms a small gain in the second run only.

## Complete five-product verification

The full-circle run completed all 1,568 photographs. Pooled logical Dice was 91.609 / 91.535%, structural Dice was 87.329 / 86.466%, and combined Dice was 91.183 / 91.027%. All 15 pooled targets passed at both seeds. Mean combined Dice was 76.599 / 76.259%. Both runs overlapped all 561 logical cases and neither flagged any of the 575 healthy products. Structural overlap remained 364 / 361 out of 432. The only change from the [local search](SITE_ENDPOINT_SEARCH.md#complete-five-product-verification) at the reported category precision was on screw bags in the second run. The later gap and item reviews are separate evaluations.
