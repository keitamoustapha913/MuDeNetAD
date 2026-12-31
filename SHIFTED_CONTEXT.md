# Verifying a suspicious patch against nearby normal examples

The [dense neural search](DENSE_RESCUE.md) pointed to both missed bottle defects. Some healthy reflections scored higher. We tested whether a similar patch appears in healthy training photographs after allowing for slight shifts.

At the strongest normalized neural response, we compare square patches 5, 9 and 17 pixels wide on the quarter-resolution grid. The patch center moves inward near borders so the full search window fits. For each training image we find the smallest root mean squared color difference within seven pixels in each direction. We take the third smallest distance across photographs so the evidence of familiarity comes from multiple images. We apply the same search to healthy validation peaks with leave-one-out normalization.

The [evaluation](shifted_context_check.py) reruns both neural fits and measures every previously empty mask. The [audit](shifted_context_audit.py) checks all 592 candidate areas against the dense records and reuses their annotated overlap counts. Matching area does not prove pixel identity.

| Distances exceeding their healthy validation maxima | Healthy alarms | Damage touched | Wrong location on damaged image |
|---|---:|---:|---:|
| 5 pixels | 10 | 2 | 1 |
| 9 pixels | 9 | 1 | 1 |
| 17 pixels | 4 | 1 | 0 |
| At least two sizes | 5 | 1 | 1 |
| All three sizes | 1 | 1 | 0 |
| All three with an extra margin | 0 | 1 | 0 |

The extra margin equals the difference between the two largest validation distances at each size. We introduced it after seeing that healthy connector 075 marginally exceeded two of the three maxima. This is a retrospective rule and requires independent evaluation. We also inspected both bottle misses when selecting the patch sizes.

The conservative check recovered 242 of 1,955 marked pixels on bottle 018, all correctly placed. That is only 22.03% Dice. The smaller patch alone also located 133 of 195 pixels on bottle 084 but produced ten healthy alarms. Neither patch search nor threshold changes solve the other misplaced proposals.

## Reviewing both kinds of predictions

The optional [OutlinePair](outline_pair.py) runs the [extent review](EXTENT_REVIEW.md) on an existing prediction and the shifted check on an empty prediction. Both use the same two context networks. Routing uses the initial mask before any changes. Replaying the two sets of changes against the seed 42 baseline modifies only bottle 049 and bottle 018.

| Metric across 1,568 photographs | Baseline | Paired replay |
|---|---:|---:|
| Physical defects with overlap | 414/432 | 416/432 |
| Mean structural Dice | 74.92% | 75.17% |
| Pooled structural Dice | 88.58% | 88.62% |
| Pooled logical Dice | 92.62% | 92.62% |
| Pooled combined Dice | 92.22% | 92.22% |
| Healthy alarms | 0/575 | 0/575 |
| Pooled targets passed | 15/15 | 15/15 |

The main inspector remains unchanged. This count replay tests the optional selection rules on previously studied products. The area checks and measured pixel counts do not substitute for a fresh end-to-end run. Sixteen physical defects still have no overlap.

## Reproduction

Use the five directories from [inventory setup](LIVE_INVENTORY.md). The [measurements](shifted_context_results.txt) contain three validation distances per healthy validation image and the candidate area and three distances per test query.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m shifted_context_check "$@" > /tmp/shifted-rerun.txt
python -B -m shifted_context_audit five_fresh_42.txt dense_rescue_results.txt /tmp/shifted-rerun.txt
python -B -m outline_pair five_fresh_42.txt local_outline_results.txt patch_context_results.txt extent_results.txt dense_rescue_results.txt /tmp/shifted-rerun.txt
python -B -m unittest tests.test_shifted_context tests.test_dense_rescue tests.test_patch_context tests.test_local_outline tests.test_extent_review
```
