# Learning to follow a faint connection

A connection can look continuous even when two loose ends sit side by side. In the [previous replay](ITEM_ALIGNMENT.md), both runs missed logical connector 000 and the second also missed 001. The [earlier retry experiment](SITE_RETRY.md) already showed that recovering a faint endpoint could help on 000. Here we learn which pixels belong to the connecting material and inspect the whole space between supports without requiring visible endpoints at inference.

## What the network learns

The same discovery procedure looks for two recurring supports that predict one another in healthy photos. Only connectors qualified. On normal training images, long connected regions reaching both supports provide approximate foreground labels. A small neural classifier sees equal samples of foreground and background colors. Its decisions are stored on a 32 by 32 by 32 color grid. This lets a short fragment survive even when it fails the original length test.

Two existing networks practice on simulated changes in the thickness and center of the resulting paths. One recognizes lasting steps and predicts their edges. The other follows overlapping ends. Within half a learned width of an existing warning, we look for columns wider than the 99th percentile in healthy training paths. We follow adjacent columns at or above that percentile. This extension cannot initiate an alarm. Previous nonempty predictions take priority.

## Why the first attempt failed

In run 7, a healthy path scored 23.43. Its apparent jump exceeded the range of simulated shifts, so the detector would reject it at inference. Yet it set the alarm threshold above the 12.92 score on 000. Applying the same eligibility check during calibration reduced the healthy maximum to 9.41. Run 42 kept its limit of 15.70.

The other problem was extent. On 001, the original run 7 proposal covered just 57 of 929 annotated pixels with 115 predicted. The material stayed roughly twice its normal width across most of the overlap, beyond the short step that triggered the warning.

Requiring the wide region to touch the prediction directly left just four correct pixels on 000 in run 7. A single column separated the step and the wider material. This observation motivated the neighborhood check. Both the choice of experiment and the final design were informed by benchmark failures.

## Newly recovered outlines

| Run | Logical photo | Annotated pixels | Correct pixels | Predicted pixels | Dice |
|---|---|---:|---:|---:|---:|
| 42 | 000 | 217 | 173 | 210 | 81.03% |
| 7 | 000 | 217 | 157 | 197 | 75.85% |
| 7 | 001 | 929 | 840 | 971 | 88.42% |

These were the only changed predictions. Run 42 already had a prediction on 001. Both runs now overlap 108 of 108 logical connector defects. Mean logical Dice across those photos rose from 84.53% to 85.28% and from 84.85% to 86.37%. The [five-product summary](FIVE_PRODUCT_PROGRESS.md#following-overlapping-connections) records the remaining misses. Small connector faults have little influence on pooled Dice, so the individual outlines are especially useful here.

## Reproduction

Run from the repository root with the five product directories in the order shown. Use the same image dependencies as the item alignment experiment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -m normal_parts.path_material "${roots[@]}" | cmp - normal_parts_path_material_results.json
.artifacts/vision/bin/python -m normal_parts.path_material_results "${roots[@]}"
.artifacts/vision/bin/python -m unittest tests.test_path_material
```

The first command after setup refits both seeds and compares the output with the archive. For each eligible product the archive gives the median width, alarm threshold, upper width percentile and nonempty proposals. Each proposal records annotated pixels, correct pixels and predicted pixels after a binary PNG round trip. The second command checks the annotation areas and replays the proposals against earlier saved counts. It does not retrain earlier stages. The shared discovery procedure still uses engineered assumptions about color, connectivity and support pairs. Transfer to unseen products remains untested.
