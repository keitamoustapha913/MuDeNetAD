# Inspecting the surface of components that move inside compartments

After the [texture check](SITE_COVER.md), both runs still missed physical damage on individual pieces of food. A fixed pixel can show a different piece in every photo. We trained a second network to inspect the surface around each learned component center.

## What the networks learn

The existing area detector looks for a repeatable number of regions in healthy images. It estimated three centers and a typical radius equivalent to 64 pixels in the original photographs. No component locations were supplied. We crop each region at the learned scale, then train SurfaceNet with 650 batches of normal crops and simulated cuts, rings and spots. The simulator changes brightness, color and local texture and supplies its own masks.

A surface warning must exceed the strongest smoothed response in normal validation crops. The connected positive region nearest that response is projected back to the photo. The check fills only empty predictions in the existing material analysis path. Only breakfast boxes qualified. The central search window, simulator, smoothing and decision rules are hand-designed.

## Why the first version raised a false alarm

The detector proposed a third center far from its usual components on healthy photo 023. Both surface networks responded strongly to the unfamiliar crop. The center itself had lower confidence than any accepted center in the 62 normal validation photos. Requiring at least that validation minimum removed the false alarm in both runs. Without this requirement, pooled structural Dice fell despite the extra detections.

| Breakfast box measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled structural Dice before | 86.71% | 86.32% |
| With all proposed centers | 86.67% | 86.27% |
| With verified centers | 86.86% | 86.37% |
| Mean structural Dice per damaged photo, before → after | 37.45% → 39.88% | 40.36% → 43.35% |
| Complete misses out of 90, before → after | 41 → 37 | 38 → 32 |
| Recovered photos | 036, 044, 050, 073 | 013, 044, 050, 054, 059, 073 |

Photo 050 illustrates incomplete localization. Seed 42 covered 435 of 698 marked pixels but highlighted 1,511 pixels. All 32 cases still missed by seed 7 were also missed by seed 42. For 19 of those 32, some marked damage fell within the estimated radius of a seed-42 center. Merely finding the component does not resolve the remaining surface errors.

## Five-product replay

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical Dice | 88.06% | 88.11% |
| Structural Dice | 86.50% | 86.08% |
| Combined Dice | 87.92% | 87.94% |
| Mean structural Dice per damaged photo | 64.40% | 64.40% |
| Physical misses out of 432 | 69 | 68 |
| Healthy alarms out of 575 | 9 | 9 |
| Pooled targets passed | 15/15 | 15/15 |
| Targets passing every single-photo omission | 13/15 | 12/15 |

Both fresh fits matched all 275 saved photo counts for both conditions. The audit compares each saved annotation area with the source mask for all 1,568 photographs. Earlier stages use archived counts. Reviewing test examples guided these choices, so a blind evaluation remains necessary.

## Reproduce the checks

Run the first two commands to refit both networks from normal images and compare per-photo pixel counts with and without the confidence requirement. The final command replays all stages and checks the five collections against the original annotations.

```sh
python -m normal_parts.site_bruise_check "$BOX" 42
python -m normal_parts.site_bruise_check "$BOX" 7
python -m normal_parts.site_bruise_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
