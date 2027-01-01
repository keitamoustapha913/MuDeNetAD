# Can the inspector detect the wrong mix of parts across different crop sizes?

The four largest complete logical misses after the [count review](CONTEXT_CENSUS.md) each had more than 130,000 annotated pixels. On bags 114 and 119 the earlier [inventory network](MOVING_BALANCE.md) flagged an unusual combination, but a confidence cutoff rejected the alarm. On bags 075 and 088 the two new count networks disagreed about a shortage.

## Separating component identity from surroundings

The [mixture check](context_mixture.py) uses the same discovered component centers at four crop sizes. From a 24 by 24 crop we remove zero, two, four or six pixels at each edge, then resize the center to the original dimensions. The existing encoder averages reflections and quarter turns. It learns to separate components within a photo while keeping the inventory totals as consistent as possible across healthy photos. Names and quantities are not supplied.

We train two networks per size. Each one must assign a larger inventory discrepancy than it observed on any healthy validation photo. We compare this with the earlier rule requiring confident individual labels. The training collection contains 360 healthy bags, with another 60 for calibration. All eight fits found a consistent rounded inventory on 360 training photos and 59 validation photos. These counts do not guarantee that the learned groups correspond to human names.

## What failed when we relaxed the confidence rule?

The following comparisons keep earlier predictions intact. Only empty masks are eligible. Each row gives the two-seed agreement for that crop. An alert uses the available space inside the enclosure because the missing component has no unique location. The comparison uses practice assignment 31 and earlier seeds 7 and 7.

| Crop side | New logical overlaps | Healthy alarms | Structural Dice |
|---|---:|---:|---:|
| 24 | 2 | 1 | 27.68% |
| 20 | 2 | 0 | 22.32% |
| 16 | 2 | 0 | 37.89% |
| 12 | 2 | 1 | 15.78% |
| All four must agree | 2 | 0 | 58.21% |

Each single size confused some damaged components with a shortage. Even one mistaken enclosure-sized prediction has a large effect on structural Dice. Requiring all eight models to agree recovered 114 and 119 while avoiding new physical warnings. The original confidence criterion on all four sizes recovered neither. Applying it to only the 20 or 16 pixel crops recovered both without new physical warnings in this replay. The evidence does not establish that the larger ensemble is necessary.

## A separate check for a missing object

On 075 and 088 only one count network raised a shortage alarm in the original orientation. Different seeds raised it on each photo. We tested accepting one alarm when a separate region classifier also cannot find enough convincing components. We use the same second-region cutoff as the previous review. This extra check only fills empty predictions. It leaves the stricter earlier rule for changing existing warnings intact.

| Additional check | Logical overlap / 137 | Logical Dice | Mean logical per photo | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| None | 112 | 89.129% | 64.770% | 58.212% | 88.555% |
| Crop agreement | 114 | 91.137% | 66.128% | 58.212% | 90.538% |
| One count alarm with region confirmation | 114 | 91.197% | 66.157% | 58.212% | 90.597% |
| Both checks available | 116 | 93.124% | 67.515% | 58.212% | 92.501% |

All eight upstream configurations gained these four logical overlaps. The new models and development photos are shared across the comparisons. The four large annotations explain why the pooled score rose by nearly four points with only four new overlaps.

## Verification and limits

The [direct review](context_mixture_live.py) refit the mixture and count networks and evaluated all 341 photos. It generated 34 mixture and 12 shortage proposals. The [report](context_mixture_report.py) checked their keys and pixel counts against the separate experiments and the earlier available-space masks. A second fit changed the mixture and count seeds from 42 and 7 to 13 and 29. Both runs wrote byte-identical proposal records. The region classifiers and earlier inspector were held fixed. This checks decisions and pixel counts, not pixel-wise mask identity.

Only four proposals changed the previous masks. The standalone review still wanted to cover much of three damaged bags, 032, 041 and 074. All three already had predictions and were protected. The empty-mask restriction is therefore important. The review should not replace earlier warnings indiscriminately.

Across all eight upstream configurations logical Dice reached 93.11% to 93.12%, mean logical Dice per defective photo reached 66.57% to 67.52% and combined Dice reached 92.46% to 92.50%. Physical Dice stayed between 56.11% and 58.21%. All 122 healthy test bags remained clear. The choice of crop sizes and decision rules followed inspection of benchmark failures. This result is retrospective. The earlier discovery screen selected screw bags alone for this route, and the [five-product hybrid benchmark](SURFACE_JOINT.md) remains separate.

## Reproduction

Use the vision environment with earlier inventory archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/screw_bag
python -B -m context_mixture_check "$root" | cmp - context_mixture.txt
python -B -m context_mixture_live "$root" | cmp - context_mixture_live.txt
python -B -m context_mixture_live "$root" --alternate | cmp - context_mixture_alternate.txt
python -B -m context_mixture_report
python -B -m unittest tests.test_context_mixture tests.test_context_census
```

For inference fit InventoryCheck.learn on healthy training and validation image lists. If it qualifies, pass the BGR photograph and preceding boolean warning mask to refine. The earlier count review must already have been applied to obtain the reported pipeline behavior.
