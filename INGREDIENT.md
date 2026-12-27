# Does a normal mixture still contain its usual ingredients?

The [material-region model](REPEATABLE.md) missed eleven breakfast boxes in which the dried-food mixture changed. When the remaining ingredient filled the same area, average color and texture could still look familiar.

## Learning a distribution of local appearances

For each learned region, a small neural network assigns patches to eight recurring color patterns. Training minimizes the difference between the observed color and the representative colors, with a penalty for using only a few patterns. The inputs are smoothed colors and their relative channel proportions. No ingredient names or defect labels enter training. These patterns can represent different lighting conditions or parts of the same ingredient.

The amount of a pattern is its mean probability across the region. Neighbor agreement measures how often two nearby pixels would share the same pattern. It averages squared local probabilities across three neighborhood sizes. Two regions can have identical total amounts but very different neighbor agreement.

We calibrate each pattern against normal training and validation photos. A pattern with no measurable normal minimum cannot trigger a shortage. We compare total amount, neighbor agreement, agreement divided by amount, a higher power of local probability, maximum local probability and the mean inside the region. We also test excluding patterns that rarely dominate a neighborhood. An additional control requires a simultaneous surplus. The new stage only acts when the previous inspector gave no warning.

## Why the first version raised alarms on good boxes

Checking any drop below the minimum normal amount produced 81 and 97 total good-box alarms. Checking for a drop below half the minimum neighbor agreement reduced those counts to 4 and 16. All additional good alarms in that second comparison came from the finely textured cereal region.

For each pattern we measure its strongest average probability in a seven-by-seven neighborhood on the reduced grid. We take its median across normal photos, then the median across the eight patterns. We only apply the shortage check to a region where that value exceeds one half. This asks whether a typical pattern can dominate a small area in a normal example. Neither coordinates nor ingredient names enter that decision.

## Results

The selected rule requires neighbor agreement below half its normal minimum in a region that passes the neighborhood test. This recovered eight of the eleven substitutions in photos 003 through 013 at each start. The exact eight differed. A threshold of three quarters recovered all eleven but added one and four good-photo alarms and reduced pooled structural Dice across five products to 41.42% and 35.63%. The half-minimum setting kept physical predictions and good-photo alarms unchanged.

| Breakfast box | Logical Dice | Mean logical Dice per photo | Logical misses | Good alarms |
|---|---:|---:|---:|---:|
| 42 before | 72.03% | 58.63% | 17 | 1 |
| 42 selected | 74.77% | 66.47% | 9 | 1 |
| 7 before | 70.45% | 58.96% | 17 | 2 |
| 7 selected | 74.29% | 68.10% | 8 | 2 |

| Five products | Logical Dice | Structural Dice | Combined Dice | Logical misses |
|---|---:|---:|---:|---:|
| 42 before | 73.06% | 41.79% | 69.32% | 191 |
| 42 selected | 73.65% | 41.79% | 69.87% | 183 |
| 7 before | 74.66% | 37.89% | 70.13% | 198 |
| 7 selected | 75.50% | 37.89% | 70.92% | 189 |

Only breakfast boxes qualified under the previous five-collection search. We refit their subdivisions and checked their sizes and agreement scores against the archive. Repeating the fit reproduced the normal neighborhood peaks and all common controls on all 275 box photos in each run. Other collections retained earlier predictions. Both runs added a warning on box 044 that missed the actual defect. The outlined region can still be much larger than an individual ingredient. The number of appearance patterns, neighborhood sizes and decision thresholds were chosen manually. Development used benchmark feedback. The hybrid results are separate.

## Reproduction

The first command reads the archive. The last two commands refit the eligible collection and regenerate the archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.ingredient_results
python -m unittest tests.test_ingredient tests.test_repeatable
out=$(mktemp -d)
python -m normal_parts.ingredient_check .artifacts/cross/breakfast_box "$out"
python -m normal_parts.ingredient_results "$out"
```
