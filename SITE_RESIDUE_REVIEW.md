# Rechecking a small warning against unexplained material

The [color review](SITE_COLOR_REVIEW.md) left three instructive errors. Both runs marked the wrong area in damaged bag 040. On photos 062 and 065 only the second run missed the extra object. The earlier [texture network](SITE_JOINT_RESIDUE.md) had evidence in all three photos, but it inspected empty predictions and required a valid assignment to the two expected lengths.

## Comparing the evidence

We reuse the network trained on approximate foreground and background labels from healthy photos. The alternate assignment takes the two strongest elongated detections independently. We use its largest connected patch of unexplained material when all of the following hold.

* The joint assignment failed its length check. A successful assignment with zero remaining foreground still counts as a success.
* The previous outline is nonempty and within the [learned template area budget](SITE_COLOR_REVIEW.md).
* The patch exceeds the maximum for independent assignment on healthy validation images. These maxima were 1,073 and 349 at half resolution in seeds 42 and 7.
* The patch covers more than twice the previous predicted area after conversion to full resolution.

Sometimes a normal shaft and a damaged end appear as a single patch. We find the point farthest from the patch boundary. If the distance at half resolution exceeds the learned compact component radius, we compare two local outlines centered there. One uses a disk whose radius comes from the distance map. The other thresholds the learned compact appearance template with Otsu's method and fills its convex hull. Narrow patches keep the network outline.

## Results

Pairs show seeds 42 and 7. Mean Dice gives equal weight to all 82 damaged bags.

| Outline | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses |
|---|---:|---:|---:|
| Incoming | 73.128 / 69.654 | 61.495 / 59.751 | 13 / 14 |
| Whole unexplained region | 73.794 / 72.582 | 62.229 / 62.351 | 12 / 11 |
| Disk for thick regions | 74.312 / 72.821 | 62.584 / 62.465 | 12 / 11 |
| Learned compact footprint | 74.275 / 73.067 | 62.555 / 62.696 | 12 / 11 |

We retained the learned footprint. On photo 040 the two runs covered 1,694 and 1,689 of 2,201 annotated pixels. The disk covered 1,784 and 1,129. The second run also recovered 3,452 of 5,876 pixels on photo 062 and 1,516 of 1,699 on photo 065. No other predictions changed.

The first run's gain depends entirely on photo 040. Its residual area of 1,086 exceeded the healthy maximum by only 13 samples. The footprint comparison is based on one example. The trigger, area ratio and placement rule were designed after inspecting benchmark errors. This is weak evidence for transfer to new examples. Only screw bags qualified for the mobile inventory.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --residue-review
python -m unittest discover -s tests -p test_site_residue_review.py
```

We reused the upstream inventories and predictions, redetected compact parts, refitted the texture classifier and recalibrated on healthy validation photos. All four alternatives passed class, reference area and overlap bounds checks on 1,568 photos per seed. A separate calculation using cached residuals, exact Euclidean distances and array placement reproduced all 341 bag records in both runs. The full pipeline was not retrained from scratch.
