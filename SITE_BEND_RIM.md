# Distinguishing a bent rim from a reflection

The [previous detector](SITE_PITCH.md) missed a bent washer and an unusually small extra part. On a third bag it marked only a fraction of a distorted ring. These three failures suggested examining the shape of the whole rim and the changes around its circumference.

## Learning from healthy bags

We sampled every fourth healthy training photo (90 bags) and all 60 healthy validation photos. The earlier inventory model supplied candidate centers, a typical scale and an expected count. For each center, we sampled brightness along 128 directions.

* A scale classifier learns to recognize artificially shrunken examples. On an empty prior mask it can flag an extra candidate beyond the expected count. The strongest brightness transitions determine the inner and outer boundaries.
* A circular convolutional network learns to locate artificially disturbed arcs. An arc can move inward or outward or lose its usual texture. Circular padding keeps neighboring directions together across the angle origin.
* Reflections also activate this network. Using the sum of its directional probabilities above the healthy validation maximum alone would flag 10 of 118 and 8 of 120 previously clear healthy photos. We measure inward displacement after correcting for imperfect centering, weight it by the network score and compare with healthy training and validation maxima. This recovered the bent sector without adding healthy alarms.
* A small existing prediction can expand to the full ring when it lies near one candidate, the fitted hole is unusually large and the summed network response exceeds the healthy validation maximum. Larger prior masks are left alone.

The choice of radial representation, perturbations, support requirements and mask rules remains engineered. We used benchmark mistakes to choose these experiments. No real defect labels entered training or calibration.

## Screw-bag replay

Each pair lists seeds 42 and 7. Pooled scores include healthy alarms.

| Cumulative step | Structural Dice (%) | Mean per damaged bag (%) | Misses out of 82 |
|---|---:|---:|---:|
| Previous | 81.92 / 82.47 | 74.82 / 75.47 | 4 / 3 |
| Small extra part | 82.14 / 82.69 | 75.88 / 76.53 | 3 / 2 |
| Inward displacement | 82.27 / 82.82 | 76.84 / 77.47 | 2 / 1 |
| Whole ring | **82.64 / 83.19** | **77.54 / 78.19** | **2 / 1** |

Only three masks changed per run. Dice rose from zero to 78.37% and 77.71% on 016, from 27.87% and 27.06% to 85.66% on 039, and from zero to 86.95% on 070. All 137 logical and 122 healthy masks stayed identical. Four and two healthy alarms remain. The structural target is still above both scores.

## Reproduction and limits

Refitting both networks on the same extracted profiles reproduced all three intermediate masks pixel for pixel on each of 341 bags in both runs. The replay used cached upstream models and masks and carried forward counts for the other four products. The separate fresh five-product run through the shortfall stage predates these checks. Three improved examples provide limited evidence for transfer to new products.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --bend
python -m unittest tests.test_site_bend_rim
```

Compare `pitch_margin`, `bend_small`, `bend_inward` and `bend_full`.
