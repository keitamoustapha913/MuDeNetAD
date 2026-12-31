# Do appearance groups follow a moving patch?

In the [masked prediction study](MASKED_POOL.md), the output groups were tied to positions. We now assign each cell to groups using a shared neural network that sees its visual features. Moving a cell leaves its assignment unchanged. A decoder tries to recover the original features from eight membership probabilities. The loss favors confident assignments and encourages the model to use multiple groups across the training set.

## Controlled movement test

In each noisy 16 by 24 grid, two square patches occupy randomly chosen positions without overlapping. Their colors are deliberately distinct. The [generator](moving_groups_control.py) makes 240 training grids and 80 new test grids. The same test examples are reused at both seeds. No patch coordinates or identities are given to the network. After fitting we use the training masks to identify the best matching group for each patch, then hold those group IDs fixed when scoring the test grids.

| Membership method | First patch mean Dice | Second patch mean Dice |
|---|---:|---:|
| Appearance, seed 42 | 99.96% | 99.92% |
| Appearance, seed 7 | 99.10% | 99.89% |
| Mean membership by position, seed 42 | 6.93% | 7.50% |
| Mean membership by position, seed 7 | 7.36% | 7.41% |
| Previous masked predictor, seed 42 | 9.25% | 8.45% |
| Previous masked predictor, seed 7 | 5.33% | 8.57% |

The [results](moving_groups_control.txt) confirm that the appearance groups follow both colors. This task measures segmentation of distinctive materials, with no tracking through time. It does not require separating multiple instances of one color, counting objects or distinguishing a defect from an unusual normal arrangement. Position-only controls have little information here by design.

Run `python -B -m moving_groups_control` and `python -B -m unittest tests.test_moving_groups` with one OpenBLAS and OpenMP thread each.
