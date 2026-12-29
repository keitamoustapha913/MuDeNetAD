# Checking whether an inventory warning has a physical explanation

Sometimes two detections describe the same part. An independent way to find the expected parts can help, but finding one of each length still leaves open the possibility of a third part. Clearing every warning with a plausible pair lost eight and nine genuine logical cases in our two runs.

## How the check works

The optional [review](normal_parts/site_contour_inventory.py) uses the [previous detector](SITE_SINGLE_SURFACE.md). It considers a warning only when its area still matches the length warning, the compact inventory is quiet and the area is within twice the normal template budget. Equal areas cannot guarantee that two masks are identical.

We estimate two recurring lengths from every eighth healthy training photo. At each length, we look for agreement on both endpoints across at least three brightness thresholds. Endpoints can appear in either order. The detector masks the resulting segments and the compact parts. A [texture network](normal_parts/site_joint_residue.py) estimates what material remains unaccounted for.

We use healthy validation images with a visible pair to measure the smallest separation between compact centers and segment axes and the largest connected patch of leftover material. If fewer than half qualify, we skip the review. Unusually close parts can produce merged contours, so we keep the warning in that case. Otherwise we clear it only when the leftover patch is within the healthy range.

For larger patches, a length-compatible template must cover more than half of the patch. We highlight that template and the independently located part of the same length if they are spatially distinct. The comparison method requires both parts to appear in the dense detector. The contour method can recover a partner missed by that detector. Only screw bags qualified. The agreement tests and outline widths are engineered choices.

## Screw-bag results

Pairs show seeds 42 and 7. Means include all 137 logical defects. Healthy alarms count photos among 122 healthy bags.

| Method | Logical Dice (%) | Mean logical Dice (%) | Logical misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Incoming | 95.318 / 95.097 | 73.887 / 74.200 | 4 / 4 | 3 / 4 |
| Clear on pair alone | 95.211 / 94.990 | 71.355 / 71.012 | 12 / 13 | 1 / 0 |
| Also require separation | 95.217 / 95.000 | 71.686 / 71.513 | 11 / 12 | 1 / 0 |
| Also check leftover material | 95.329 / 95.137 | 73.887 / 74.200 | 4 / 4 | 1 / 0 |
| Outline duplicate with two dense matches | 95.427 / 95.218 | 75.073 / 75.266 | 4 / 4 | 1 / 0 |
| Outline duplicate with contour partner | 95.468 / 95.276 | 75.512 / 75.884 | 4 / 4 | 1 / 0 |

The contour partner improved four logical outlines and worsened two for seed 42. All eight changed logical outlines improved for seed 7. No damaged bag prediction changed. Pooled structural Dice rose to 80.188% and 79.847% solely because the metric includes false positives on healthy photos. Six damaged bags still had zero overlap per run.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --contour-inventory
```

The reported replay reused the fitted upstream models and prior predictions for both seeds. We checked all six variants against independently counted label and target areas across 1,568 photos per seed. This is a retrospective development comparison. We used benchmark failures to guide the design.
