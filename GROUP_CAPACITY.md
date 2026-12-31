# Can the learned groups express the required outlines?

This diagnostic uses the annotations to choose the best possible union of regions on each defective image. **These numbers are upper bounds for the specified partitions. They are not detector results.** No choices or labels from this calculation enter training or inference.

The [appearance groups](MOVING_GROUPS.md) often assign several objects to one visual class. We compare selecting an entire class with selecting each connected piece independently. We use four-way connectivity on the cell grid. We also evaluate fixed groups obtained by averaging training membership by position. Nearest-neighbor resizing keeps each pixel in exactly one group. The detector's bilinear mask resizing differs slightly, so these bounds apply only to this diagnostic. We report mean Dice per defective image, whereas the main targets use pooled Dice.

## Logical anomalies

Each pair shows seed 42 followed by seed 7. Values are percentages.

| Product | Images | Moving whole | Moving pieces | Fixed whole | Fixed pieces |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 142 | 52.72 / 52.95 | 70.10 / 71.95 | 51.72 / 52.20 | 65.89 / 68.61 |
| Breakfast box | 83 | 51.29 / 52.05 | 79.72 / 78.99 | 76.93 / 63.80 | 79.90 / 80.54 |
| Screw bag | 137 | 38.97 / 39.16 | 67.66 / 66.07 | 37.21 / 36.74 | 41.59 / 42.24 |
| Pushpins | 91 | 27.31 / 26.37 | 75.09 / 75.79 | 19.68 / 19.22 | 64.91 / 65.49 |
| Splicing connectors | 108 | 38.46 / 37.87 | 80.36 / 80.58 | 39.63 / 39.34 | 57.33 / 54.15 |

## Structural anomalies

| Product | Images | Moving whole | Moving pieces | Fixed whole | Fixed pieces |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 94 | 20.62 / 20.88 | 53.55 / 52.72 | 19.84 / 21.02 | 33.53 / 39.23 |
| Breakfast box | 90 | 17.00 / 17.56 | 62.69 / 57.70 | 23.06 / 19.05 | 25.82 / 35.71 |
| Screw bag | 82 | 6.82 / 7.48 | 57.56 / 56.38 | 6.34 / 6.32 | 12.27 / 12.50 |
| Pushpins | 81 | 2.97 / 2.50 | 43.29 / 41.88 | 1.07 / 0.81 | 15.21 / 12.59 |
| Splicing connectors | 85 | 18.91 / 18.32 | 60.68 / 60.57 | 14.45 / 14.42 | 33.07 / 32.06 |

Separating disconnected pieces helps on every collection. It still leaves substantial error even with perfect selection, especially for physical damage. The next model needs finer spatial detail and a way to split touching objects and reconstruct missing ones. A stronger classifier limited to choosing these same regions would retain the shape constraint.

## How the bound is computed

We sort regions by the fraction of each region covered by the annotation and test every prefix. At optimal Dice D on a zero-to-one scale, removing any included region with precision below D/2 would increase Dice. Adding any excluded region with precision above D/2 would also increase Dice. Therefore a sorted prefix attains the optimum. The tests compare the algorithm with exhaustive enumeration on small partitions.

The [records](group_capacity_results.txt) cover all 993 defective photos. Each entry is indexed by seed (42, 7), assignment (moving, fixed) and granularity (whole, pieces). The audit checks coverage and that splitting a region never reduces the optimum. Use the five product directories in [inventory setup](LIVE_INVENTORY.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m group_capacity_check "$@" > /tmp/shape-rerun.txt
python -B -m group_capacity_audit five_fresh_42.txt /tmp/shape-rerun.txt
python -B -m unittest tests.test_group_capacity
```
