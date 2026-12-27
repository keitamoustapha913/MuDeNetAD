# Which visual quantities stay constant when parts move?

The [shared patch model](MASKED_MOSAIC.md) missed 130 and 131 of 137 logical screw-bag defects with connected scoring. A patch can look equally plausible at many positions in a bag. We therefore tried measuring how much of each visual pattern appears in the entire photo.

## What the model learns

We trained a single neural encoder on normal patches from all five collections. Each patch receives 64 nonnegative weights that add to one. The training task is to reconstruct patch color and texture from a weighted combination of learned prototypes. These are patterns of appearance. We do not yet know whether any single prototype represents a whole object.

Imagine two normal bags with a part on opposite sides. Adding the left half of the first to the right half of the second can produce a bag with two copies or none. The amount of material in real bags should vary less than in these artificial combinations.

We divide each photo into 16 blocks. For each collection we measure how the sums of the encoder outputs vary across normal photos. We also compute the covariance expected if the 16 blocks came from independently sampled photos. A generalized eigenvalue calculation finds weighted combinations of patterns whose total varies least relative to this control. We remove directions with almost no variation in the mixed blocks. No sample mixing is needed at inference.

We rank the combinations using the ratio of actual variance to mixed variance on normal validation images. Each warning threshold is the largest absolute departure from the training average on those same validation photos. A separate control ranks individual encoder outputs without combining them. We examine the first, first four and first eight quantities. Only the most extreme departure relative to its limit supplies the outline.

## How to show where something is missing

The local projection marks unusually strong changes in the direction of the warning. The support projection highlights the area where the measured quantity varied in normal photographs. It thresholds the spatial standard deviation and fills a convex hull. This can cover a large region when the location of an absent object is unknown. It can also highlight unrelated areas. The outline rule and block partition are engineered.

## Initial results at 32 by 32 patches

Each pair of numbers shows seeds 42 and 7. The encoder weights are common across products for each seed. The linear combinations, support maps and calibration are learned separately per collection. None of the earlier hybrid predictions enter these scores.

| Product | Lowest validation variance ratio for one pattern | Lowest ratio for a learned combination |
|---|---:|---:|
| Juice bottle | 0.334 / 0.379 | 0.052 / 0.077 |
| Breakfast box | 0.266 / 0.391 | 0.156 / 0.309 |
| Screw bag | 0.160 / 0.172 | 0.083 / 0.044 |
| Pushpins | 0.078 / 0.131 | 0.023 / 0.020 |
| Splicing connectors | 0.509 / 0.793 | 0.046 / 0.046 |

The validation ratios are selection statistics. They cannot establish performance on independent photos. With one learned quantity and the support projection, five-product pooled logical Dice reached 26.53% / 28.43% versus 24.26% / 26.20% for individual patterns. Clean alarms increased from 12 / 26 to 20 / 32 out of 575.

On screw bags the learned combination scored 11.89% / 14.08% pooled logical Dice, compared with 5.15% / 2.68% from the earlier context network with connected scoring. Mean logical Dice per defective bag was only 3.01% / 3.39%. Monitoring eight combinations raised pooled logical Dice to 28.16% / 24.44% but produced 19 / 18 good-bag alarms instead of 1 / 0. A stable quantity does not guarantee accurate counting.

## Does the timing of spatial averaging matter?

We trained the same reconstruction objective on a finer 64 by 64 grid and compared two orders with identical weights. Early averaging combines four neighboring descriptors before neural encoding. Late averaging encodes the four independently and then averages the resulting weights. Both use a 32 by 32 output grid and the same projection rule. The comparison with the original 32 by 32 experiment also changes the training samples and input scale.

| Seed | Averaging | Screw-bag logical Dice | Mean per logical bag | Completely missed logical bags | Good-bag alarms | Five-product logical Dice | All good alarms |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | Early | 21.12% | 7.56% | 97/137 | 0 | 25.68% | 37/575 |
| 42 | Late | 20.09% | 6.38% | 110/137 | 0 | 18.20% | 50/575 |
| 7 | Early | 22.42% | 6.99% | 107/137 | 0 | 26.06% | 44/575 |
| 7 | Late | 24.47% | 8.40% | 100/137 | 0 | 27.52% | 19/575 |

All four comparisons use the first learned combination and its support area. Finer descriptors consistently helped on bags compared with the coarse experiment. The order of averaging did not consistently improve the result. Across the five collections, early averaging at the finer scale decreased pooled logical Dice at both starts compared with the original learned quantity. The existing hybrid remains unchanged.

A broad support mask is reasonable for a missing object that could have occupied many positions. It is a poor explanation for a misplaced or extra object. The next comparison should distinguish shortages from surpluses and test whether a learned representation of individual objects can narrow the affected area. These are development results on familiar collections.

## Reproduction

The first two commands regenerate the archives using only normal images for training and calibration. The two reports read the archives and verify test keys and target areas. Each report prints pooled logical, structural and combined Dice, mean structural Dice, structural misses, good-photo alarms, mean logical Dice and logical misses. The second array is specific to screw bags.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(.artifacts/cross/breakfast_box .artifacts/five/splicing_connectors .artifacts/five/pushpins .artifacts/cross/screw_bag ~/Downloads/juice_bottle)
python -m normal_parts.conserved_check normal_parts_conserved.xz "${roots[@]}"
python -m normal_parts.fine_quantities normal_parts_fine_quantities.xz "${roots[@]}"
python -m normal_parts.conserved_results
python -m normal_parts.conserved_results normal_parts_fine_quantities.xz
python -m unittest tests.test_conserved tests.test_fine_quantities tests.test_masked_mosaic tests.test_mosaic_mass
```
