# Where did the misplaced material land?

In breakfast box 044 a small patch of cereal sits beside the fruit. The [previous pipeline](SITE_MATERIAL_FRAME.md) marked the usual cereal region at seed 42. Its 73,472 predicted pixels missed all 3,612 annotated pixels. Seed 7 gave an empty prediction. On photo 047 both runs marked more than 148,000 pixels for a defect covering 10,393 pixels.

## Learning the source of a texture

The original material classifier checks for mixing inside a compartment that has multiple subdivisions. A spill across separate compartments violates a different relationship. A texture normal in one part of the box can be unusual in another.

The [new review](normal_parts/site_misplaced_texture.py) trains on patches from the interior of each automatically discovered compartment. The training label is the compartment that supplied the patch. The network receives no food names or image coordinates.

We measure how much detail remains when we subtract a blurred grayscale image at each of three scales, then average the absolute differences over two window sizes. A small neural classifier learns to predict the compartment from these six texture measurements. We train on every third healthy image and calibrate using all healthy training and validation photos.

For each compartment, we measure how strongly patches resemble another compartment. We compare peaks using two window sizes. Both must exceed the corresponding healthy maximum, and only one compartment can show this pattern. If two compartments have exchanged contents, the earlier prediction stands.

We trace a connected outline on a grid sampled every two pixels. If the detector found repeated items inside the affected compartment, the median distance from the outline pixels to their nearest item center must exceed the learned radius. This helps separate material between items from physical damage on an item. The review can fill an empty prediction or replace a whole source region marked alone or with the destination. It leaves local warnings untouched.

## Testing the decisions

At seed 42, texture alone produced a peak of 0.795 on 044 for the larger window, above the healthy maximum of 0.770. At seed 7 the corresponding values were 0.824 and 0.798. With only this window, some healthy photos also exceeded the threshold in the opposite direction. Requiring both windows removed those alarms.

Both runs also responded to structural defects 044 and 062 inside individual fruit. An unguarded texture outline on structural photo 044 scored 78.1% and 54.0% Dice. The prior outline scored 69.34% in both runs. The position check kept the prior physical damage predictions.

We explored multiple smoothing widths, cutoffs and texture scales after seeing benchmark failures. These remain engineered choices. The [earlier texture comparison](SITE_ORIGIN.md) used different regions and a different incoming detector. Its individual scores are not a controlled comparison with this experiment.

## Results on the two changed photos

Pairs show seeds 42 and 7. Both runs use the same test images.

| Logical photo | Before Dice | After Dice | New predicted area | New overlap |
|---|---:|---:|---:|---:|
| 044 | 0 / 0% | 80.07 / 79.62% | 3,312 / 4,140 | 2,772 / 3,086 |
| 047 | 9.83 / 9.79% | 71.65 / 70.08% | 7,428 / 8,704 | 6,384 / 6,692 |

The old region on 047 overlapped 7,790 true pixels. The new outlines sacrificed some of those pixels while eliminating more than 138,000 false positives per seed. The new method detected one additional logical case at each seed.

| Breakfast box metric | Before | After |
|---|---:|---:|
| Pooled logical Dice (%) | 89.174 / 89.391 | 91.208 / 90.744 |
| Mean logical Dice per defective photo (%) | 86.300 / 84.607 | 88.009 / 86.292 |
| Logical photos with overlap out of 83 | 82 / 80 | 83 / 81 |
| Pooled combined Dice (%) | 88.902 / 88.761 | 90.456 / 89.784 |
| Mean combined Dice per defective photo (%) | 67.194 / 65.067 | 68.015 / 65.876 |

## Five-product replay

We refitted the regional branch from source photos and compared it with a second run using the previously discovered group and color calibration. Both reported the same regional scores and the same pixel counts for photos 044 through 047. Comparing all 275 regional rows with the prior configuration showed changes only on 044 and 047. The other four products bypassed this branch. We reused the preceding predictions for unchanged photos and checked all 1,568 annotation areas.

| Dice (%) | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical | 90.486 | 90.073 |
| Pooled structural | 87.329 | 86.466 |
| Pooled combined | 90.171 | 89.708 |
| Mean logical per defective photo | 81.593 | 81.206 |
| Mean structural per damaged photo | 66.054 | 65.281 |
| Mean combined per defective photo | 74.833 | 74.278 |

Both runs passed all 15 pooled targets. There were 2 and 5 logical misses out of 561, and 68 and 71 structural misses out of 432. Neither run flagged a healthy photo. The improvement rests on two known examples in one category. Transfer to other products is unproven.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --misplaced-texture "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--material-frame` for the preceding configuration.

## Fresh verification

A new end-to-end run of `--misplaced-texture` finished successfully on all 1,568 photos. Both seeds reproduced the reported five-product pooled logical Dice of 90.486% and 90.073%, structural Dice of 87.329% and 86.466%, and combined Dice of 90.171% and 89.708%. Mean combined Dice per defective photo was 74.833% and 74.278%. Neither run flagged any of the 575 healthy photos. This verifies the earlier texture checkpoint before the later profile and inventory changes. It uses the same benchmark.
