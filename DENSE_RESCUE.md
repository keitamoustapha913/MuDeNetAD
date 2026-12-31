# Why did 17 physical defects have empty predictions?

The [boundary review](EXTENT_REVIEW.md) can correct an existing alarm. We tested a separate fallback on every empty prediction in the [seed 42 baseline](five_fresh_42.txt). These 592 photographs include 575 healthy products and 17 damaged products. The fallback leaves the other 976 masks unchanged.

## Looking across the entire photograph

We evaluated the two [patch networks](PATCH_CONTEXT.md) at every position on the quarter-resolution grid. The neural score uses the lower logit across seeds, followed by squared softplus and Gaussian smoothing. A second field measures local color and texture deviations from normal images. The joint field takes their geometric mean after calibration.

We divide each signal by 20 plus the largest nearby value on normal validation images. Each validation photograph is excluded from its own local reference. An alarm requires exceeding the largest calibrated validation peak for that method. Before applying the threshold, we also record the component around the strongest response above 20% of its height. Annotations enter only after generating those masks.

| Method | Candidates touching damage out of 17 | Correct overlaps above threshold | Healthy alarms out of 575 | Pooled targets retained |
|---|---:|---:|---:|---:|
| Local appearance | 3 | 1 | 10 | 13/15 |
| Neural context | 2 | 0 | 12 | 14/15 |
| Joint | 3 | 0 | 8 | 13/15 |

The local method also raised an alarm outside the annotated damage on breakfast box 049. No method warrants enabling this fallback by default.

## Cases with any candidate overlap

Each cell gives overlapping pixels divided by proposed pixels before applying the alarm threshold. A dash means no overlap.

| Photo | Annotated pixels | Local | Neural | Joint |
|---|---:|---:|---:|---:|
| Bottle 018 | 1,955 | — | 242/242 | 397/410 |
| Bottle 084 | 195 | — | 133/151 | 170/185 |
| Breakfast box 009 | 793 | 671/2,737 | — | — |
| Connector 019 | 1,166 | 456/1,309 | — | — |
| Connector 044 | 438 | 235/285 | — | 216/287 |

Only the local candidate on connector 044 cleared its threshold. Both neural bottle peaks landed inside the damage. On the other 12 damaged images all three methods chose an outline with zero correct pixels. Lowering a threshold alone cannot fix those selections. The next experiment compares the strongest neural patch against shifted normal examples to test whether a familiar reflection can be distinguished from damage.

## Reproduction

Use the five directories in [inventory setup](LIVE_INVENTORY.md). The [records](dense_rescue_results.txt) store peak divided by threshold, the candidate count triple, one plus the number of local maxima stronger than the highest cell touching the annotation, and that cell's score divided by threshold. The last two values are diagnostic and null on healthy images. A cell can touch damage even when its center is outside.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m dense_rescue_check "$@" > /tmp/dense-rescue-rerun.txt
python -B -m dense_rescue_audit five_fresh_42.txt /tmp/dense-rescue-rerun.txt
python -B -m unittest tests.test_dense_rescue tests.test_patch_context tests.test_local_outline tests.test_extent_review
```
