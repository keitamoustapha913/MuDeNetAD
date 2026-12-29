# Predicting the normal path of a thin extension

After the [direction check](SITE_CELL_DIRECTION.md), three pushpin defects had overlap in the first run and none in the second. The second classifier found the correct ends in all three photos. Its scores for 006, 016 and 072 were 6.94, 7.55 and 4.11. The highest healthy validation score was 7.58. That one high response prevented the system from drawing any of the three outlines.

## Two views of the same end

The [extension check](normal_parts/site_cell_extensions.py) now has an option to score an aligned crop and its reflection across the long axis. We average the two scores before applying the same rule to healthy validation and test examples. The threshold remains the maximum healthy response or zero, whichever is higher. The two thresholds changed from 3.83 and 7.58 to 4.77 and 2.17. All three missed ends passed in the second run. The separate image evidence checks still apply.

## Learning where the point should be

Previously we extended a straight line from the center of the plastic body. A small error in the angle can move that line several pixels away from the point. Following the observed bend can also move the expected path toward the defect.

We trained a [small convolutional network](normal_parts/site_cell_centerline.py) on intact ends. We selected clear, long ridges from normal crops and measured their sideways positions in four successive windows. Each window contains eight columns. These measurements supply the training targets. The two runs had 1,083 and 1,084 training crops.

The network sees only the first 16 columns of the aligned crop, including the base and four columns of the first measurement window. The other three windows are hidden. Reflecting a crop reverses the sign of the desired sideways offsets. We train on both views and combine their predictions after reversing the sign. Interpolation gives the expected path. The earlier tracing method still supplies the observed path and the decision about whether the point is broken or bent.

The color filters, window sizes, line width and tracing rules remain engineered. The network learns the offsets from normal examples. We compared alternatives and examined test failures during development, so this is a retrospective experiment.

## Results on 310 pushpin photos

Pairs show seeds 42 and 7. On 1,021 clear healthy validation ends per run, the mean absolute error in the three hidden windows fell from 1.079 pixels in both runs to 0.523 and 0.543 pixels. This compares against the automatically extracted ridge positions, which are approximate.

| Metric | Previous | Reflected scoring only | Also predict path |
|---|---:|---:|---:|
| Logical Dice | 91.545 / 91.168% | 91.545 / 91.168% | 91.545 / 91.168% |
| Structural Dice | 85.071 / 84.156% | 85.071 / 84.628% | 85.745 / 85.466% |
| Combined Dice | 91.436 / 91.052% | 91.436 / 91.059% | 91.447 / 91.073% |
| Mean structural Dice per damaged photo | 77.008 / 73.847% | 77.008 / 76.678% | 78.611 / 78.544% |
| Damaged photos with overlap out of 81 | 76 / 73 | 76 / 76 | 76 / 76 |

Both runs passed 85% structural Dice. Removing each damaged photo in turn left minimum scores of 85.405% and 85.107%. There were no alarms on 138 healthy trays and no changes to the logical cases.

The first run improved 15 photos and lowered Dice on six (006, 070, 072, 074, 078 and 079). The largest loss was 10.26 percentage points on 006. The second improved 18 and lowered Dice on five (070, 074, 078, 079 and 080). The largest loss was 5.33 points on 079. Both missed 005, 011, 024, 037 and 067. Shrinking the predicted offsets according to validation error reduced the worst losses but gave lower mean and pooled structural Dice in both runs.

## Five-product standalone results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.665% | 88.584% |
| Pooled structural Dice | 86.302% | 85.194% |
| Pooled combined Dice | 88.433% | 88.270% |
| Mean combined Dice per defective photo | 67.014% | 66.889% |

Fourteen of 15 product-level targets now pass in both runs. Screw bag structural Dice remains 76.523% and 71.506%. Across the five products, both runs still missed 123 of 432 damaged products. The pooled scores give large defects more influence than small ones.

## Verification and limitations

We reloaded the pushpin photos and ran the cell and color stages using previously discovered groups. Separate prototype fits using cached foreground models reproduced predicted areas, reference areas and overlaps for all 310 photos in both runs. The final masks overlapped 28,610 and 28,070 of 32,867 annotated structural pixels. We checked reference areas on all 1,568 photos, retaining previous results for the other four products. The complete pipeline was not retrained on all five. A blind evaluation remains necessary.

For a full evaluation, set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --cell-centerline "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
