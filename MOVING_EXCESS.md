# Which copies explain an extra part?

The [remaining material check](MOVING_REMAINDER.md) touches 44 of 137 logical defects on screw bags. When a bag contains five compact parts, looking at only the strongest four can suggest an incorrect mix. A broad shortage warning then covers much of the bag. We tested whether learning which group has too many copies could narrow these warnings and recover smaller misses.

## Fit on healthy bags

Use the [intact crop network](MOVING_EVIDENCE.md) to score all twelve candidate patches. Require a score above both 0.5 and the strongest spare response on normal validation images. The 0.5 safeguard was chosen after reviewing low scoring false alarms on this benchmark. The network's output is an average over cells and rotations, without probability calibration.

When more than the expected number qualify, use the [inventory encoder](MOVING_BALANCE.md) to group the patches. Highlight every member of any group exceeding its rounded expected count. Similar copies can be indistinguishable. We use a brightness threshold on the median training crop for each group to estimate its outline. This assumes bright parts and retains the engineered patch search. New local warnings take precedence over earlier broad ones.

## Replaying the same 341 photographs

| Method | Logical photos touched | Pooled logical Dice | Mean logical Dice | Pooled combined Dice |
|---|---:|---:|---:|---:|
| Previous warnings | 44 | 80.12% | 27.63% | 76.82% |
| Only fill empty predictions | 52 | 80.33% | 32.73% | 77.03% |
| Highlight all qualifying parts | 52 | 83.72% | 33.33% | 80.12% |
| Excess group with shared outline | 52 | 83.89% | 35.16% | 80.29% |
| Excess group with separate outlines | 52 | 83.90% | 35.31% | 80.31% |

Seeds 42 and 7 matched in all rows. Taking just the weakest extra detections touched 50 logical cases with mean Dice of 30.56% and 30.49%. Using the original template rank instead of the neural crop score with separate group outlines reached 33.43% mean logical Dice. The validation limit alone produced four and one healthy warnings. The additional confidence safeguard cleared all 122 healthy photos.

The selected check changed 12 logical photos, including four broad warnings, and one damaged bag. Mean Dice on those 12 logical photos was 88.19%. Across all defective photos mean combined Dice rose from 17.29% to 22.30%. Pooled structural Dice reached only 0.89%. There is no dedicated physical detector here. The 85 remaining logical misses and dependence on benchmark feedback limit the conclusion. This experiment is separate from the [hybrid detector](FIVE_PRODUCT_PROGRESS.md).

## Reproduce

Two independent extractions and fits reproduced the saved records. The audit uses earlier saved counts for unaffected photos. Its columns give seed, candidate rule, outline rule, replacement policy, logical and structural overlap counts, healthy alarms, pooled and mean logical Dice and pooled and mean combined Dice.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_excess_check .artifacts/cross/screw_bag | cmp - moving_excess_results.txt
python -B -m moving_excess_audit
python -B -m unittest tests.test_moving_excess tests.test_moving_remainder tests.test_moving_balance tests.test_moving_evidence
```
