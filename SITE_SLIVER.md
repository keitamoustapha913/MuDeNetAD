# Separating a narrow obstruction from a change in fill level

A narrow object can change the average color of several rows. On bottle photo 006 the earlier detector marked 11,707 pixels for a defect occupying 2,809. The full-width warning included large parts of the normal bottle neck. Other narrow changes were missed entirely.

## Learning a local outline

Use the long axis of the discovered material region and examine the end with more free space. On bottles this gives a 151 by 302 pixel window crossing the material boundary. We align each healthy photo, group it by its learned appearance and measure normal color and variation at each pixel. This gives a separate reference for each of the three variants.

Train a convolutional network on 335 healthy photos with soft artificial ellipses of varying size, angle, brightness and color. The detector sees signed color differences, differences divided by normal variation plus a small floor and their magnitude. It predicts which pixels changed at one third resolution.

A local warning requires a peak above the largest smoothed discrepancy on 54 healthy validation photos. A change covering most of the learned width needs stronger evidence. Leave earlier warnings outside the window alone and keep only connected predictions touching strong differences. The initial wider neural outline shortened two correct fill-level warnings in seed 42. Requiring a positive median brightness change across the suspect pixels preserved those warnings. This choice favors bright obstructions and may miss dark ones.

The window selection, synthetic shape distribution, thresholds and merging rules were designed manually. Test failures influenced the investigation. The model learns the location from normal images and does not receive product names or annotated defects during training.

## Bottle replay

Pairs give seeds 42 and 7. Pooled scores include healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 94 |
|---|---:|---:|---:|
| Previous | 74.97 / 75.33 | 54.87 / 55.48 | 19 / 18 |
| Threshold on local differences | 78.08 / 78.35 | 60.75 / 60.76 | 15 / 15 |
| Network above 0.5 | 78.45 / 79.17 | 61.48 / 62.26 | 15 / 15 |
| Network above 0.2 | 78.92 / 79.36 | 62.09 / 62.35 | 15 / 15 |

The local comparison accounts for most of the pooled gain. The network improved the outlines further. In seed 42 the final mask on 006 contained 3,360 pixels and retained 2,277 correct pixels. On 010 the same technique cut the overlap from 5,312 to 2,774 pixels, losing much of the submerged portion. This is a remaining weakness.

Logical and healthy predictions were unchanged in the final replay. Combined bottle Dice reached 82.83% and 82.92%. Across all five products the replay reached 84.12% and 83.78% pooled structural Dice. Both runs still passed 13 of 15 pooled targets. Structural localization on bottles and bags remains below 85%.

## Verification

A separate fit from the raw healthy photos using the same discovered region reproduced the reference statistics, network parameters and validation limit. All three output variants matched on all 330 bottle photos at both seeds. The earlier masks and other products' counts were cached. Full pipeline retraining and an independent blind test remain outstanding.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --slivers
python -m unittest tests.test_site_sliver
```
