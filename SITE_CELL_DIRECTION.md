# Orienting a broken component from its surviving point

The [component identity check](SITE_CELL_IDENTITY.md) improved intact pushpins with unfamiliar colors. The largest remaining structural error was a small fragment next to a divider in 015.png. The detector found the surviving end, but it placed most of the missing plastic on the wrong side. Subtracting the median background before template matching did not fix the orientation. The divider obscures much of the metal point.

## Learning the appearance of an extension

The [direction check](normal_parts/site_cell_direction.py) reuses the aligned healthy components and their average silhouette. A thin ridge repeatedly appears on one side of the silhouette. Its central pixels supply positive examples. The adjacent flanks, body and outer background supply negatives. We also include desaturated negatives to reduce confusion with gray dividers.

A small neural network sees each pixel's three color channels after subtracting their mean. It learns to recognize the extension without knowing the position or angle of the object in the tray. The two runs used 237 and 61 aligned training components. Different foreground estimates affect how many objects pass the alignment filter.

## Placing the missing part

The earlier shape check has to find a single undersized object first. The new check searches directions around its center. It compares the network's evidence along a narrow strip with the evidence on either side. The winning direction must agree with the short axis of the surviving fragment. Otherwise the earlier template match stands.

We refine the angle by fitting a line to the centers of supported cross sections. We place the intact silhouette at the surviving end and mark the material absent from the photo. The inward shift from the template peak depends on the fragment area. The shape assumptions, agreement threshold, shift rule and outline operations remain engineered.

## Results on 310 pushpin photos

Pairs show seeds 42 and 7. The middle column uses the winning radial direction without fitting the line.

| Metric | Previous | Radial search | With line fit |
|---|---:|---:|---:|
| Logical Dice | 91.545 / 91.168% | 91.545 / 91.168% | 91.545 / 91.168% |
| Structural Dice | 83.318 / 82.378% | 84.757 / 83.784% | 85.071 / 84.156% |
| Combined Dice | 91.406 / 91.022% | 91.430 / 91.045% | 91.436 / 91.052% |
| Mean structural Dice per damaged photo | 75.593 / 72.419% | 76.753 / 73.548% | 77.008 / 73.847% |

| Damaged photo | Previous Dice | New Dice |
|---|---:|---:|
| 000.png | 81.12 / 76.01% | 90.67 / 90.79% |
| 002.png | 80.12 / 79.51% | 89.86 / 87.86% |
| 007.png | 87.65 / 90.48% | 91.58 / 91.12% |
| 015.png | 10.29 / 9.74% | 89.44 / 89.59% |
| 017.png | 78.42 / 77.30% | 90.60 / 89.36% |

Only these five photos changed. Every individual Dice score improved or stayed the same. Removing any one damaged photo still left a minimum structural gain of 0.54 and 0.56 percentage points. The first run barely passes the strict 85% threshold and the second falls short. Five and eight damaged photos still have no overlap. Three of the extra misses in the second run involve bent or shortened points.

## Five-product standalone results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.665% | 88.584% |
| Pooled structural Dice | 86.293% | 85.176% |
| Pooled combined Dice | 88.432% | 88.269% |
| Mean combined Dice per defective photo | 66.883% | 66.505% |

Fourteen product targets pass in the first run, thirteen in the second. Screw bags remain below 85% structural Dice in both.

## Verification and limitations

We reran the cell and color stages on reloaded pushpin photographs with existing discovery inputs. A separate prototype fit using cached foreground estimates reproduced all 310 rows of predicted area, annotated area and overlap per seed. We checked reference areas on all 1,568 photos, retaining previous results for the other four products. The complete pipeline was not retrained on all five. We inspected benchmark errors during development. These results are retrospective and do not establish generalization.

For a full evaluation, set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --cell-direction "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
