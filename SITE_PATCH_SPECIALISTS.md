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

### What changed when each photo received every edit?

All five products contributed 1,568 test photos in the same held-out order. Pairs are seeds 42 and 7. Healthy alarms count photos out of 575 and structural overlaps count damaged photos out of 432.

| Training and prediction | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean structural Dice (%) | Structural overlaps | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Original mixed | 28.798 / 29.886 | 30.201 / 16.637 | 29.068 / 28.110 | 12.872 / 7.933 | 116 / 103 | 10 / 9 |
| Balanced mixed | 27.731 / 30.318 | 23.911 / 19.246 | 27.379 / 28.836 | 11.782 / 8.255 | 105 / 109 | 9 / 9 |
| Original copy | 31.471 / 32.029 | 22.756 / 21.688 | 30.166 / 30.355 | 10.844 / 10.948 | 135 / 143 | 21 / 37 |
| Balanced copy | 30.635 / 31.752 | 24.390 / 24.744 | 29.843 / 30.763 | 10.541 / 10.641 | 127 / 131 | 19 / 20 |
| Original majority | 28.714 / 31.693 | 30.794 / 19.364 | 29.051 / 30.071 | 13.150 / 8.375 | 117 / 104 | 11 / 9 |
| Balanced majority | 28.075 / 32.231 | 28.589 / 22.936 | 28.216 / 31.021 | 12.419 / 8.754 | 111 / 109 | 11 / 8 |

The copy specialist improved pooled structural Dice by 1.634 and 3.056 percentage points while raising 2 and 17 fewer healthy alarms. It also lost 8 and 12 structural overlaps and mean structural Dice fell slightly. The mixed classifier and majority vote improved pooled Dice in only one run. Two initializations are insufficient to establish stability. The original default stays in place.

## Can the classifier see the edit?

Two successive 3 by 3 convolutions allow the classifier to use a 5 by 5 neighborhood. When all 12 input channels are zero everywhere in that neighborhood, the network cannot distinguish that input from a clean all-zero patch at the same distance from the crop boundary. The original photograph can still be visibly different. The range measurements discarded the distinction.

The following percentages are shares of positive training pixels within sampled crops after balancing. The first column checks only the center. The other three check the full receptive field, including zero padding. Values round to one decimal place.

| Product | No center signal for replacements | No neighborhood signal for color | For moves | For replacements |
|---|---:|---:|---:|---:|
| Juice bottle | 77.6% | 0.0% | 2.7% | 14.0% |
| Breakfast box | 74.4% | 0.6% | 0.3% | 18.2% |
| Screw bag | 86.3% | 0.0% | 4.7% | 26.1% |
| Splicing connectors | 82.6% | 0.1% | 9.3% | 12.1% |
| Pushpins | 88.3% | 0.0% | 1.2% | 39.1% |

We tested treating synthetic positives with an entirely zero neighborhood as background. This changes the loss on those cells and reduces the number of positive examples. A nonzero neighborhood does not guarantee that the evidence comes from the edit. To reproduce, add `--visible` to `--balanced --specialists` and compare the first two columns. We refit only the mixed classifier for the visibility check. The two columns differ only in outline growth. Training inputs and masks from the balanced prototype matched those regenerated by the committed training function exactly on all five collections. Both checks used cached image grids and reference features.

| Balanced mixed training | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean structural Dice (%) | Structural overlaps | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Original labels | 27.731 / 30.318 | 23.911 / 19.246 | 27.379 / 28.836 | 11.782 / 8.255 | 105 / 109 | 9 / 9 |
| Zero neighborhoods as background | 29.189 / 29.568 | 23.124 / 15.988 | 28.561 / 27.703 | 10.953 / 7.779 | 104 / 103 | 12 / 9 |
| Original labels with median | 28.074 / 31.242 | 24.253 / 22.033 | 27.709 / 30.087 | 11.834 / 8.677 | 105 / 109 | 9 / 9 |
| Zero neighborhoods as background with median | 29.342 / 30.545 | 23.960 / 17.128 | 28.790 / 28.679 | 11.060 / 8.065 | 104 / 103 | 12 / 9 |

With original outline growth the first run lost one damaged screw bag. The second gained two pushpin trays but lost six breakfast boxes, one screw bag and one connector. Both runs lost structural Dice under either growth rule. Relabeling ambiguous cells did not recover information discarded by the representation. A useful next test is to retain distances to typical healthy appearances even for observations inside the normal range.
