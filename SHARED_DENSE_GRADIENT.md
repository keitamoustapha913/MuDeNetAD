# A change in color means more on a short screw

The [side damage check](SHARED_DENSE_FLANK.md) recovered two chipped screws. It still missed bag 022. A section of a short screw had changed appearance, but the threads were still visible. The change fell within the variation seen along some healthy long screws.

## Compare sections of the same part

The [color check](normal_parts/shared_dense_gradient.py) uses the positions and length classes from the inventory model. It straightens each part, measures two color differences across its width and compares 20-pixel sections along the shaft. Its score is the largest color distance between two sections. The two measurements are red minus blue and green minus the average of red and blue.

We measured the largest score in the first 96 healthy training bags and 60 validation bags. The pairs below show training seeds 42 / 7.

| Part | Largest healthy score | Score on bag 022 |
|---|---:|---:|
| Short | 18.60 / 18.63 | 31.93 / 29.88 |
| Long | 32.26 / 32.91 | — |

A single threshold based on the largest healthy score missed 022 in both runs. Comparing short screws with short screws exposed the change. The two length classes were learned earlier. Keeping a separate threshold per class is a design choice.

## Decide which section changed

A warning across the entire shaft included many undamaged pixels. We trained a small convolutional network on the color measurements from 96 healthy bags. During training we shifted color along a randomly chosen interval with gradually fading edges. This provides a known location for each artificial change.

Asking the network to mark each location independently gave a short warning in run 42 and a blank prediction in run 7. We then used the two most different sections as references. We split the shaft at the point that best separates those colors and used the network's average score on each side to choose which side to highlight.

| Method | Dice on bag 022 | Pooled structural Dice |
|---|---:|---:|
| Common threshold | 0 / 0% | 83.639 / 83.228% |
| Separate thresholds, whole shaft | 53.70 / 50.06% | 83.607 / 83.167% |
| Network at each location | 55.28 / 0% | 83.755 / 83.228% |
| Network chooses a section | 77.08 / 73.38% | 83.832 / 83.398% |

The final method found 634 of 805 annotated pixels in both runs. It highlighted 840 / 923 pixels in total. The [paired report](shared_dense_gradient.txt) shows that only bag 022 changed. The archives matched an independent replay on all 682 predictions.

## Progress since the length study

| Measure | Before both surface studies | After both surface studies |
|---|---:|---:|
| Physical hits out of 82 | 76 / 75 | 79 / 78 |
| Mean structural Dice per damaged photo | 73.156 / 72.290% | 76.064 / 75.023% |
| Pooled structural Dice | 83.223 / 82.858% | 83.832 / 83.398% |
| Logical hits out of 137 | 137 / 137 | 137 / 137 |
| Healthy alarms out of 122 | 0 / 0 | 0 / 0 |
| Pooled combined Dice | 95.385 / 95.277% | 95.395 / 95.286% |

The experimental inventory detector still falls short of 85% structural Dice. Photos 014, 036 and 038 had no overlap in either run. Run 7 also missed 032. The one-split assumption can fail for a stain in the middle or multiple damaged regions. The check skips existing warnings, including misplaced ones. Development used benchmark feedback. This study covers one product and leaves the main five-product inspector unchanged.

## Reproduce

Run from the repository root in the project environment.

```bash
python -m normal_parts.shared_dense_gradient_report .artifacts/cross/screw_bag \
  42 shared_dense_flank_42.txt.xz 7 shared_dense_flank_7.txt.xz
python -m unittest tests.test_shared_dense_gradient
```

Add `--save-to DIRECTORY` before the first seed to save the final predictions in an empty directory.

## Could correcting the remaining misses reach 85%?

No. The [pixel audit](shared_dense_overlap_audit.txt) hypothetically replaces only predictions with zero overlap on damaged bags with their perfect annotations. Every partial outline and healthy prediction stays fixed. These hypothetical scores are upper bounds for that intervention, never model results.

| Run | Correct pixels now | Predicted plus annotated pixels | Missed defect pixels | Misplaced pixels removed | Best possible Dice from fixing complete misses alone |
|---|---:|---:|---:|---:|---:|
| 42 | 122,688 | 292,698 | 1,299 | 0 | 84.346% |
| 7 | 122,711 | 294,277 | 1,953 | 543 | 84.322% |

The detector also needs better outlines where it already found some damage. Photos 068 and 017 account for 2,273 and 2,113 incorrect pixels respectively in both runs, counting both missed and extra pixels.

```bash
python -m normal_parts.shared_dense_overlap_audit .artifacts/cross/screw_bag \
  42 shared_dense_gradient_42.txt.xz 7 shared_dense_gradient_7.txt.xz
```
