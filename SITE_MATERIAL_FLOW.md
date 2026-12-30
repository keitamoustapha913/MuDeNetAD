# Which material belongs here?

Imagine a breakfast box where all the ingredients are present but two of them are thoroughly mixed. Highlighting one ingredient's usual location misses much of the problem. A tiny piece of cereal among the fruit is different. In that case, marking the whole fruit compartment is excessive.

The [material experiment](normal_parts/site_material_flow.py) starts from the [shape experiment](SITE_CELL_POSE.md). It uses the same procedure on all five training collections. The existing texture model discovers recurring regions of color and checks for changes in their texture. We require at least two colored regions and a region that separates into two parts. Each part must have an interior after a seven-by-seven erosion on the feature grid. Only breakfast boxes qualify. The screw bag produced two thin strips without usable interiors. This gate still relies on engineered assumptions.

## How the network learns

We use every fourth healthy training image, 88 of 351, for the new texture models. We extract 18 measurements of local color, brightness and texture every eight pixels on a 512 by 640 image. We reuse the 62 healthy validation boxes. No test masks enter training, calibration or prediction.

* **Material identity.** A classifier learns from patches inside the discovered regions and surrounding background. The training label is the region where a patch came from. To detect mixing we check how often neighboring patches give ambiguous classifications after smoothing. Ambiguity must exceed the healthy maximum. Both materials must still have at least two thirds of the smallest healthy share, and confidence inside a material must drop below 90% of the weakest healthy interior. If so we highlight the pair together.
* **Local damage.** A [normalizing flow](normal_parts/site_item_density.py) learns which combinations of measurements are typical given the patch coordinates and its approximate region membership. We average scores over three by three patches. Each region and the background get separate limits from their strongest validation responses. We compare the full regions with interiors inset by two grid steps. The combined version keeps the stronger normalized response. A peak above one starts a warning. The outline follows connected pixels above 40% of the peak around responses reaching more than 99% of it.
* **Inventory.** Retain existing texture, item and color inventory alarms unless the mixing check fired. For other regional predictions, require confirmation from missing color ranges or low coverage of an isolated region. Low coverage must fall below the normal minimum and stay below 105% of the corresponding minimum when the region expands by three steps. Otherwise use the local damage estimate.
* **Transferred material.** Count the predicted amount of each outside material inside the compartment. A value above its healthy maximum triggers a closer look. Highlight patches where the total probability of outside material exceeds half. In paired regions this includes exposed background. In isolated regions the background can appear between movable items and is excluded.
* **Unfamiliar color.** For remaining blanks, apply the [seven-pixel color control](SITE_CELL_POSE.md#can-unfamiliar-colors-alone-recover-the-blanks) at 1.5 times the validation maximum.

## Breakfast-box comparison

Pairs show seeds 42 and 7 on the same 275 photos. Pooled Dice includes false positives on healthy photos. The mean gives each damaged photo equal weight.

| Policy | Logical Dice (%) | Structural Dice (%) | Mean structural Dice (%) | Logical overlap / 83 | Structural overlap / 90 | Healthy alarms / 102 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 83.021 / 83.839 | 67.917 / 66.649 | 20.554 / 19.562 | 81 / 80 | 28 / 28 | 4 / 3 |
| Recognize a mixture | 83.021 / 83.839 | 77.308 / 76.081 | 21.964 / 20.972 | 81 / 80 | 28 / 28 | 4 / 3 |
| Keep only confirmed material and item alarms | 85.188 / 85.475 | 84.671 / 85.074 | 16.110 / 16.148 | 75 / 74 | 16 / 16 | 0 / 0 |
| Full region flow | 85.174 / 85.454 | 85.326 / 85.464 | 27.273 / 23.971 | 75 / 74 | 36 / 32 | 2 / 4 |
| Interior flow | 85.177 / 85.456 | 85.287 / 85.595 | 28.056 / 25.648 | 75 / 74 | 39 / 35 | 3 / 4 |
| Both flow estimates | 85.172 / 85.456 | 85.350 / 85.576 | 28.401 / 25.621 | 75 / 74 | 39 / 35 | 3 / 4 |
| Restore inventory evidence | 85.374 / 85.809 | 85.350 / 85.576 | 28.401 / 25.621 | 77 / 77 | 39 / 35 | 3 / 4 |
| Localize transferred material | 85.854 / 86.263 | 85.578 / 85.613 | 29.524 / 26.430 | 83 / 83 | 40 / 35 | 3 / 4 |
| Check unfamiliar colors | 85.854 / 86.263 | 85.665 / 85.685 | 31.259 / 27.566 | 83 / 83 | 43 / 37 | 3 / 4 |

For example, the first run previously marked 61,140 pixels on logical photo 045 with zero overlap. The new material check marked 8,953 pixels, of which 6,999 were correct. Both runs recovered overlap on all previously missed logical photos. The final color check improved coverage on three and two damaged photos. Compared with the previous pipeline, four and seven previously overlapping structural predictions lost overlap.

## Why the 85% result is fragile

The 15 largest structural masks account for 82.33% of defective pixels. The other 75 photos score just 29.48 / 25.72% pooled structural Dice when we include all healthy false positives. Dropping a single damaged photo can lower the full score to 84.73 / 84.74%. The benchmark informed our model choices. A blind test is still needed.

We drew 10,000 samples of 90 damaged photos with replacement using NumPy's default generator with seed 2026. Healthy false positives stayed fixed. The middle 95% of pooled structural scores ranged from 76.98 to 90.29% and from 77.22 to 90.12%. Just 57.94 / 57.95% of draws exceeded 85%. The paired improvements over the previous model were more consistent, with middle 95% ranges of 11.95–23.90 and 12.64–25.97 percentage points.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --materials .artifacts/cross/breakfast_box
```

For all five products use the same command with the following paths in place of the last argument.

```bash
~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
