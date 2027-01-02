# When two screws look like one long part

This experiment reviews warnings from the [stand-alone screw bag detector](SHARED_DENSE_SECOND_END.md). The main five-product inspector is unchanged. The two runs use different training seeds on the same 341 test photos.

One healthy bag triggered a warning because two screws pointed in opposite directions and shared part of the picture. The length estimates counted the same space twice. A second estimate based on appearance suggested one short screw and one long screw. That explanation reduced the shared area from 1,046 to 391 pixels.

The review clears a duplicate-long warning only when the entire prediction matches that warning, both heads have positive scores, appearance suggests opposite length classes and both measured lengths exceed the midpoint between the two normal lengths. The drop in shared area must exceed the 95th percentile measured on healthy examples, with a minimum threshold of zero.

Two other healthy bags triggered color warnings from reflections. We kept the first 96 healthy training photos for learning and added the remaining 264 to the 60 healthy validation photos for calibration. The review only revisits a prediction that exactly matches the original color warning and disappears entirely under the wider calibration. Before clearing it, the detector checks for two visible heads and enough shaft evidence to identify an unusually short part. In run 7 this relocated one warning onto a real logical defect, covering 311 of its 792 pixels with a 711-pixel prediction.

## What changed?

The [paired results](shared_dense_conflict.txt) separate the color, overlap and length checks. A hit means at least one correctly highlighted pixel. Each pair shows seeds 42 / 7.

| Measure | Before | After |
|---|---:|---:|
| Healthy warnings out of 122 | 1 / 2 | 0 / 0 |
| Logical hits out of 137 | 134 / 133 | 134 / 134 |
| Physical hits out of 82 | 75 / 74 | 75 / 74 |
| Mean logical Dice per defective photo | 85.369 / 83.416% | 85.369 / 83.718% |
| Mean structural Dice per defective photo | 71.248 / 70.384% | 71.248 / 70.384% |
| Pooled logical Dice | 95.584 / 95.427% | 95.602 / 95.490% |
| Pooled structural Dice | 81.530 / 80.397% | 82.261 / 81.901% |
| Pooled combined Dice | 95.311 / 95.150% | 95.329 / 95.211% |

Every physically damaged photo kept its original prediction. Pooled structural Dice improved entirely because it includes false positives on healthy photos. Both runs remain below the 85% structural target. Test failures informed these rules, so zero false alarms here cannot establish the rate on new bags.

## Why keep the original color check elsewhere?

We tested the [color check alone](shared_dense_coverage.txt) across all five products, before any inventory or other checks. Each arrow shows the move from validation alone to validation plus unused healthy training photos.

| Product | Defective photos hit, 42 | Healthy alarms, 42 | Defective photos hit, 7 | Healthy alarms, 7 |
|---|---:|---:|---:|---:|
| Juice bottle | 128 → 86 | 1 → 0 | 128 → 98 | 0 → 0 |
| Breakfast box | 49 → 44 | 1 → 1 | 78 → 46 | 2 → 0 |
| Screw bag | 6 → 1 | 0 → 0 | 8 → 0 | 2 → 0 |
| Pushpins | 12 → 2 | 8 → 0 | 17 → 2 | 8 → 0 |
| Splicing connectors | 29 → 22 | 1 → 1 | 35 → 23 | 2 → 0 |

The wider calibration lost hits on every product in both runs. We kept it confined to this inventory review. The hand-designed checks can still suppress a real defect if it resembles a normal reflection or overlap.

## Reproduce the reports

Run from the repository root in Bash with the project Python environment active.

```bash
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.shared_dense_coverage_report "${roots[@]}"
python -m normal_parts.shared_dense_conflict "${roots[@]}" "${roots[2]}" \
  42 shared_dense_second_end_42.txt.xz 7 shared_dense_second_end_7.txt.xz
python -m unittest tests.test_shared_dense_conflict
```
