# Do color changes and moved parts need separate detectors?

The [patch range detector](SITE_PATCH_RANGES.md) starts a warning at a high score and spreads it through neighboring positive scores. On healthy breakfast boxes, 27.49% and 53.67% of grid cells had positive scores in the two runs. A small warning can therefore spread over a large normal area. These percentages describe where warnings could spread, before checking whether one actually started.

We tested two changes. First, require a growing outline to exceed both zero and the typical healthy score at that location, estimated by the median over healthy validation photos. Second, train separate classifiers for color shifts and copied patches. Copies include movement within a photo and replacement from another photo at the same position.

Each classifier trains on four products for 240 updates. The fifth supplies healthy reference and calibration images. The [specialists](normal_parts/site_patch_specialists.py) share 48 clean crops per source. Color training adds 48 edited crops and copy training adds 96. The edit schedule repeats every three photos and the 48 photos repeat three times in order. Consequently only 16 distinct source photos receive color edits and 32 receive copies. Training size and photo identity also vary between classifiers, so we cannot attribute differences solely to the edit type.

## Five-product comparison

Pairs show seeds 42 and 7. The rows follow the command's output order. All classifiers share the same direct projection alarm. A strong direct signal alone can therefore satisfy a majority vote. Except in the first row, all outlines use the healthy median condition.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Overlaps out of 432 | Healthy alerts out of 575 |
|---|---:|---:|---:|---:|
| Original mixed classifier | 30.201 / 16.637 | 12.872 / 7.933 | 116 / 103 | 10 / 9 |
| Mixed with median | 30.697 / 19.085 | 12.974 / 8.368 | 116 / 103 | 10 / 9 |
| Color | 15.745 / 11.374 | 12.991 / 11.292 | 105 / 91 | 13 / 12 |
| Copy | 22.756 / 21.688 | 10.844 / 10.948 | 135 / 143 | 21 / 37 |
| Union of specialist outlines | 22.730 / 21.619 | 10.894 / 11.053 | 136 / 145 | 24 / 42 |
| Average specialist scores before starting and growing | 23.926 / 15.114 | 13.314 / 12.025 | 118 / 102 | 20 / 20 |
| Any of three starts, mixed outline | 28.348 / 18.884 | 12.929 / 10.231 | 127 / 154 | 24 / 44 |
| Two of three starts, mixed outline | 30.794 / 19.364 | 13.150 / 8.375 | 117 / 104 | 11 / 9 |

Most of the pooled improvement in the last row already appears with the median alone. Voting with the median recovered one more damaged photo per run compared with the original classifier. Its logical Dice was 28.714 / 31.693% and combined Dice was 29.051 / 30.071%. Combined performance declined slightly in the first run. The much larger difference between runs remains unresolved. This standalone test does not change the hybrid detector.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_patch_ranges --specialists "${roots[@]}"
python -m unittest tests.test_site_patch_specialists tests.test_site_patch_ranges tests.test_site_grid_resolution tests.test_site_transfer_residual
```

Refitting all three classifiers from cached training crops and target measurements reproduced the prototype pixel counts for every photo, method and seed. Both runs use the same test collection. Benchmark feedback informed this experiment.

## Controlling which photos receive each edit

The original training schedule repeated the same ordered list of 48 photos three times. Since the edit type cycled every three photos, each photo always received the same type. To separate edit type from photo identity, rotate the list by zero, one and two positions on successive passes. Each photo is now the target of one color shift, one within-photo move and one replacement from a neighboring photo. The donor can change as a consequence of reordering.

Run the same command with both `--specialists --balanced`. This is opt-in. The unchanged mask sequence preserves ellipse positions, sizes and the sampling of training crops. Both schedules use the same reference photos, source order, update count, validation images and test data. The specialist training set sizes remain unequal. The schedule controls photo coverage within each edit type, so it cannot establish that one type is intrinsically more useful.
