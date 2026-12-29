# Which material remains after accounting for the expected parts?

After the [patch palette review](SITE_PATCH_PALETTE.md), several foreign objects looked similar in color to the usual contents of a screw bag. On damaged bags 062, 067 and 068 alone, the first run missed 15,818 annotated pixels. We tried looking for familiar material in places that none of the detected components could explain.

## Learn from the normal inventory

On every sixth healthy training photo, the existing detector proposes compact components and oriented shapes for elongated components. We use its highest-ranked detections as approximate labels. We sample 384 positions inside the predicted objects and 384 positions in the learned enclosure more than ten pixels away. A network learns to distinguish these examples using brightness and local contrast measured at three scales. It has no object names or supplied component coordinates.

The first version chose the two highest-scoring elongated detections independently. In healthy validation photo 016 the two best candidates traced nearly the same screw from opposite ends. Both measured about 58 aligned samples. The other screw remained unexplained. This made a large leftover region look normal during calibration.

## Assign the components together

The new check considers all ordered pairs of distinct candidates for the two learned lengths. It rewards detector confidence and penalizes discrepancies from the expected length and overlap between outlines. It abstains when either measured length exceeds the learned tolerance. The independent control skips both joint assignment and the tolerance gate.

We retain the largest connected region where the network estimates a foreground probability above 0.95 and the nearest assigned component is more than ten pixels away. Its area must exceed the maximum on healthy validation images. Only empty predictions qualify.

Sometimes the leftover object is another copy of a familiar part. If an unused candidate of a familiar length covers more than half of the leftover area, we mark the convex hull of that area and the matching assigned component. Either copy could be the extra one. Otherwise we keep the network outline.

## Screw-bag comparison

Pairs show seeds 42 and 7. Scores are Dice percentages.

| Method | Logical | Structural | Combined | Mean combined per defective photo |
|---|---:|---:|---:|---:|
| Previous | 80.299 / 85.074 | 52.445 / 52.193 | 79.807 / 84.543 | 55.547 / 58.303 |
| Independent | 80.299 / 85.111 | 54.494 / 54.072 | 79.837 / 84.603 | 55.882 / 59.333 |
| Joint assignment and length check | 80.376 / 85.111 | 58.853 / 54.726 | 79.979 / 84.612 | 58.341 / 59.611 |
| Close small gaps | 80.376 / 85.111 | 58.989 / 55.019 | 79.981 / 84.617 | 58.359 / 59.675 |
| Convex hull | 80.381 / 85.121 | 59.134 / 55.585 | 79.974 / 84.631 | 58.344 / 59.845 |
| Include duplicate counterpart | 80.440 / 85.157 | 58.853 / 54.726 | 80.042 / 84.658 | 58.698 / 59.919 |

The final method recovered three and two missed logical defects and six and three missed structural defects. Both runs still missed 26 of 82 damaged bags. The ten healthy alarms in each run were unchanged. A convex hull improved pooled structural overlap slightly but reduced first-run mean structural Dice from 44.505% to 44.360%.

**The first combined pass is fragile.** Omitting one bag at a time lowered combined Dice below 80% in 46 of 341 checks. The minimum was 79.934%. The second run stayed above 84.567%. This sensitivity analysis removes photos from the metric without retraining.

## Scope and verification

This remains a hybrid experiment. Only screw bags qualified for the paired mobile inventory. The assignment costs, two-length assumption, distance and probability thresholds, and duplicate policy are engineered. We explored thresholds and outlines after inspecting benchmark errors. The experiment does not show blind generalization.

We reused upstream detectors and incoming predictions, reloaded the original photos, redetected compact and elongated components, retrained the texture network and recalibrated each comparison. All per-photo counts matched the exploratory run. All six methods passed image class, annotation area and overlap bounds checks across 1,568 photos per seed. The other four products were unchanged.

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --joint-residue
python -m unittest discover -s tests -p test_site_joint_residue.py
```
