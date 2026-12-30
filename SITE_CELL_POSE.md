# How can we find a bent tip when the color looks normal?

The [color and divider review](SITE_CELL_PALETTE.md) missed 46 of 81 damaged trays at both training seeds. A bent metal point can have exactly the colors of a good point. Its shape and direction provide evidence that color alone misses.

## Learning from normal examples

The [shape experiment](normal_parts/site_cell_pose.py) reuses models from earlier hybrid experiments on the compartments discovered by the newer pipeline. It gets site centers by scaling the discovered rectangles to the original photograph. The same normal-image checks apply to every collection. Only pushpins qualified for these steps.

1. Estimate which colors belong to recurring objects. Rotate each foreground component into a common orientation using its longest direction. Train a detector on artificial bends and a [path decoder](SITE_AXIS_PATHS.md) on simulated bends and erasures. Compare a fixed strip against the two paths the decoder predicts for the expected and observed point.
2. Learn the median silhouette and look for [incomplete shapes](SITE_BREAK.md). If a local warning fits poorly, check whether a broken object in the same compartment explains it. Keep the existing inventory warning when the previous stage identified a shortage or surplus without a more specific outline.
3. For an apparent surplus, remove the best match to a familiar shape and inspect the remainder. A [small neural classifier](SITE_EXTRA_SHAPE.md) learns from normal outlines and artificially filled outlines. Replace the warning only when the model finds an unfamiliar addition. For a local warning or an empty prediction, separately check for [material outside the expected objects](SITE_UNASSIGNED.md). Calibrate that check on healthy images and require agreement with any existing local warning.
4. For an unchanged surface warning, try a [whole-object outline](SITE_RECOLORED.md). A small network learns to predict overlap from the body match and the contrast along the expected extension. Healthy objects and artificial expansions of their silhouettes provide the training pairs. The model must predict at least 0.75 overlap before replacing the warning. A divider alone cannot trigger this step.

## What changed?

The pairs below use seeds 42 and 7 on the same 310 photos. Mean structural Dice gives each of the 81 damaged trays equal weight. Overlap means at least one correctly highlighted pixel.

| Pushpin policy | Pooled logical Dice (%) | Pooled structural Dice (%) | Mean structural Dice (%) | Damage overlap |
|---|---:|---:|---:|---:|
| Previous color and divider review | 91.962 / 92.180 | 51.702 / 51.787 | 33.122 / 33.141 | 35 |
| Fixed strip on empty predictions | 91.962 / 92.180 | 56.072 / 56.042 | 51.150 / 51.056 | 62 |
| Neural path decoder | 91.962 / 92.180 | 57.920 / 58.493 | 55.071 / 55.887 | 62 |
| Fragment completion | 91.962 / 92.180 | 66.013 / 66.293 | 68.027 / 68.700 | 76 |
| Review incomplete shapes | 91.962 / 92.180 | 66.724 / 67.034 | 69.189 / 69.960 | 76 |
| Replace any earlier warning | 78.407 / 77.427 | 69.281 / 69.724 | 70.894 / 71.781 | 77 |
| Preserve inventory warnings | 91.962 / 92.180 | 69.281 / 69.724 | 70.894 / 71.781 | 77 |
| Check surplus shapes | 91.962 / 92.180 | 77.982 / 78.471 | 74.822 / 75.691 | 77 |
| Check residual material | 91.962 / 92.180 | 83.193 / 83.603 | 77.879 / 78.690 | 78 |
| Fit whole-object outline | 91.962 / 92.180 | **85.654 / 86.073** | **78.905 / 79.722** | 78 |

Unrestricted replacement lost overlap on 22 / 24 logical photos. Preserving inventory warnings recovered all of them without reducing structural Dice. The residual check changed four damaged photos in each run, including one complete miss. The three remaining complete misses were 005, 011 and 067.

The final outline changed seven damaged photos in each run. Of 32,867 actual defective pixels, 27,206 / 27,423 were correctly highlighted out of 30,658 / 30,853 predicted. Dropping any one damaged photo left pooled structural Dice at or above 85.228 / 85.667%. All 91 logical photos had overlap and none of the 138 healthy trays triggered an alarm. Combined Dice reached 91.866 / 92.087%, with a mean of 80.166 / 81.133% across the 172 defective photos.

## How sensitive is the result to the mix of photos?

We sampled 81 damaged trays with replacement 10,000 times using NumPy's default random generator seeded with 2026. Each draw uses the same photo indices for the previous and final predictions. We sum predicted, actual and overlapping pixel counts before computing Dice. Healthy trays contribute no predicted pixels for either policy.

| Measure | Seed 42 | Seed 7 |
|---|---:|---:|
| Middle 95% of resampled structural Dice | 82.73–88.07% | 83.29–88.38% |
| Middle 95% of paired gains | 27.45–41.12 points | 27.76–41.54 points |
| Resamples above 85% | 68.18% | 78.34% |

The gain persists across many mixes of these photos. The absolute target is less secure. These intervals describe variation within the development sample and cannot measure generalization to a new collection.

## What this establishes

The newer learned layout supports the shape models without supplied coordinates. We reused existing hybrid components with engineered simulations, thresholds and decisions about when each model applies. The changes increase reliance on those decisions. Only one product qualified, and benchmark errors informed development. This experiment does not establish that a neural network independently discovered the reasoning strategy or that it transfers to unfamiliar products.

## Reproduction

Run the following command and read the last column of each row. The first column is the earlier matched outline, the second is the previous color and divider result. The test masks enter only when scoring the candidate masks.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --pose .artifacts/five/pushpins
```

For all five products replace the last argument with the following paths.

```bash
~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
