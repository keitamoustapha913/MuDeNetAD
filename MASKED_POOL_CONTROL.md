# Can the network learn a relationship between distant patches?

We created a small test where we know the correct relationship. Two distant squares change color between pictures. In one training set, reversing the first square's color channels gives the expected color of the other. In the control, the second color comes from a different picture. We use 240 training pictures per condition and the same 80 new paired pictures for testing. The square coordinates are used to make and evaluate this synthetic test. The model receives only the feature grids.

## What the network learns

The [model](masked_pool.py) hides alternating blocks of cells, varying their size and offset during training. It learns how much each visible position contributes to each of eight summaries. A small neural network combines the summaries. A second set of learned weights distributes the predicted values back across the grid. Training minimizes squared error on hidden cells. These spatial weights stay fixed after training, so they cannot track an object moving freely between locations.

We hide the entire second square at test time. We compare the network's prediction with the correct target and with the target from another test picture. The target values never enter the visible summaries.

| Training relationship | Seed | Correct target preferred | Genuine error | Swapped error |
|---|---:|---:|---:|---:|
| Paired | 42 | 80/80 | 0.046 | 1.310 |
| Paired | 7 | 79/80 | 0.059 | 1.273 |
| Independent | 42 | 33/80 | 0.936 | 0.915 |
| Independent | 7 | 33/80 | 0.976 | 0.903 |

In all four fits, each square's 25 cells chose the same dominant output group within the square, and the two squares chose different groups. Even independent squares grouped cleanly. The pairing control is necessary to distinguish grouping from relationship learning.

This is evidence that the network can use distant information in a controlled setting. The synthetic task alone cannot establish that it learns semantic parts in industrial photographs. The [measurements](masked_pool_control.txt) include per-fit errors and group counts.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m masked_pool_control
python -B -m unittest tests.test_masked_pool
```
