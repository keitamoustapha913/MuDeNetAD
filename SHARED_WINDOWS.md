# Do nearby visual patterns belong together?

The [previous experimental model](MOVING_ROLES.md) overlapped only 23 / 31 of 91 logical pushpin defects and 27 / 25 of 108 logical connector defects. Individual patches can look familiar even if their surroundings have changed. We tested whether learning how features vary together within a neighborhood helps. All pairs of results below use training seeds 42 / 7 on the same test photos.

## What was learned

The [runner](normal_parts/shared_windows_check.py) trains one 64-way patch encoder on healthy images from the first three products. For each of five products, the [review](normal_parts/shared_windows.py) learns the average and covariance of the encoder outputs around each of 32 × 32 positions using healthy training images. It averages over squares of width 1, 5 and 11 patches. Each location gets a diagonal regularizer equal to 10% of its mean variance with a floor based on the collection mean. The correlated score measures Mahalanobis distance. A comparison ignores covariance between channels.

Alternating healthy validation images estimate score offsets and scales. The remaining healthy images set a maximum alarm threshold and a 95th percentile region growth threshold after three-by-three smoothing. The multiscale options take the largest standardized deviation per position before smoothing. The same procedure runs on every product. It still assumes spatial alignment and uses manually chosen scales.

## Evidence across 1,568 photographs

| Standalone score | Logical Dice | Structural Dice | Healthy alarms / 575 |
|---|---:|---:|---:|
| Single patch | 31.49 / 32.33 | 9.90 / 12.49 | 12 / 15 |
| Five across | 35.31 / 35.26 | 36.84 / 35.99 | 10 / 9 |
| Eleven across | 33.63 / 32.99 | 13.18 / 10.46 | 13 / 34 |
| Multiscale independent | 35.66 / 35.27 | 24.32 / 22.41 | 25 / 29 |
| Multiscale correlated | 32.63 / 32.61 | 20.89 / 23.46 | 14 / 15 |

The middle scale improved on single patches in both runs. Modeling correlations across all scales reduced false alarms and lowered logical Dice compared with independent channels. This does not isolate a benefit from covariance at the middle scale.

## Which prediction should take priority?

The [report](normal_parts/shared_windows_report.py) replays saved counts from the previous experiment. Only one entire mask is chosen per photograph. The new predictions were generated from images. Earlier predictions were held fixed. Dice values are percentages.

| Policy | Logical | Mean logical per image | Structural | Combined | Logical overlaps / 561 | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 49.58 / 50.01 | 25.79 / 29.29 | 7.36 / 12.46 | 41.16 / 43.76 | 263 / 296 | 34 / 44 |
| Five across on empty predictions | 50.35 / 50.10 | 28.81 / 30.44 | 15.13 / 16.00 | 43.23 / 44.28 | 297 / 310 | 42 / 52 |
| Five across first | 55.35 / 51.77 | 31.54 / 32.17 | 16.36 / 15.51 | 47.69 / 46.17 | 296 / 309 | 42 / 52 |

| Product | Previous logical Dice | Five across first | New logical overlaps |
|---|---:|---:|---:|
| Juice bottle | 35.24 / 38.36 | 51.28 / 50.51 | 104 / 105 |
| Breakfast box | 38.67 / 38.51 | 52.86 / 47.41 | 47 / 54 |
| Screw bag | 84.20 / 84.25 | 83.97 / 84.25 | 90 / 92 |
| Pushpins | 27.27 / 25.59 | 28.07 / 25.48 | 23 / 32 |
| Splicing connectors | 44.88 / 53.33 | 35.86 / 34.35 | 32 / 26 |

The initial problem persists. Connector overlap increased slightly while pooled Dice declined sharply. On 15 logical connector replacements in each run, the new masks removed a net 668,678 / 1,592,152 predicted pixels, including a net loss of 433,477 / 1,186,604 correct pixels. On boxes the corresponding losses were only 46,210 / 27,309 correct pixels out of 3,403,230 / 2,615,395 fewer predicted pixels. Pushpins accounted for 28 healthy alarms in each run. These retrospective comparisons informed scale and priority selection. They do not establish blind performance or change the hybrid inspector.

## Reproduce

Run from the root in the vision environment. The comparison checks the saved per-photo counts, which do not encode the full masks.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    python -B -m normal_parts.shared_windows_check "$seed" "${roots[@]}" | cmp - "shared_windows_$seed.txt" || exit 1
done
python -B -m normal_parts.shared_windows_report
python -B -m unittest tests.test_shared_windows
```
