# When does a warning cover too much of a compartment?

The [standalone detector](SITE_ASSORTMENT.md) often recognized that something was wrong but highlighted a whole compartment for a small foreign object. In the first run, breakfast boxes accounted for 1,695,209 false positive pixels on healthy and physically damaged photos. On photo 031 the warning covered 81,984 pixels for a 675-pixel defect.

## Learning to recognize local texture

For each automatically discovered material, sample 256 locations per healthy training photo. At each location measure color, variation in color and fine detail at three scales. Whiten these measurements so that common variations in lighting and texture have less influence.

A small neural network learns to distinguish healthy measurements from copies with random noise added. We compare this with the distance from the average healthy measurement in the same space. Neither method sees defect labels during fitting.

For each material, smooth the scores and measure the 99.9th percentile over healthy validation locations. Record the largest connected patch above that threshold on any validation photo.

* If the previous warning matches one learned region and its usual material still occupies most of the interior according to the material classifier, replace it with a patch larger than that healthy maximum. Otherwise preserve the warning.
* If the previous prediction is empty, the final option requires more than twice that maximum before raising a new warning. The less restrictive comparison triggered two and three additional healthy alarms.

The percentile, noise distribution, scale choices and area multiplier are engineered. We investigated the failures on the benchmark, so these results need blind validation.

## Breakfast boxes

Paired results use seeds 42 and 7. Pooled Dice includes healthy alarms. The per-photo column averages over 90 physically damaged boxes.

| Method | Logical Dice (%) | Structural Dice (%) | Mean structural per photo (%) | Combined Dice (%) | Physical misses | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 83.87 / 82.85 | 50.74 / 52.37 | 20.07 / 20.71 | 74.53 / 74.40 | 47 / 49 | 6 / 5 |
| Distance | 82.96 / 81.90 | 59.17 / 60.83 | 25.64 / 25.69 | 77.33 / 76.96 | 47 / 49 | 6 / 5 |
| Neural refinement | 83.87 / 82.85 | 60.31 / 62.32 | 26.64 / 27.03 | 78.46 / 78.18 | 47 / 49 | 6 / 5 |
| Also raise new warnings | 83.87 / 82.83 | 60.52 / 62.61 | 30.82 / 31.77 | 78.49 / 78.24 | 41 / 41 | 8 / 8 |
| Require twice the area for new warnings | 83.87 / 82.85 | 60.53 / 62.58 | 30.13 / 30.27 | 78.50 / 78.23 | 42 / 44 | 6 / 5 |

The final option changed 16 and 15 physical predictions, recovering five complete misses per run. On 031, the first run now marked 2,224 pixels and overlapped 576 defective pixels. The outline is still too large. On 040 it marked 1,696 pixels and recovered only 1,458 of 4,439 defective pixels.

Across all five products the standalone detector reached 56.81% and 57.07% pooled structural Dice, 86.23% and 86.02% combined Dice and unchanged logical Dice of 89.53% and 89.24%. Physical misses fell to 212 and 211 of 432.

## Verification

We refit the networks from 351 healthy boxes and calibrated on 62 healthy boxes. Repeating inference with the first fits and the refitted limits reproduced all four masks on 275 photos per seed. The final masks on healthy and logical photos matched the previous stage exactly. Other products retain their earlier counts. The full command includes all earlier stages.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --texture
python -m unittest tests.test_site_tile_texture
```
