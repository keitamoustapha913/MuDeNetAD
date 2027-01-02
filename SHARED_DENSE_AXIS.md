# Which way does the missing section point?

The [tip study](SHARED_DENSE_TIP.md) found part of the logical defect on bag 100 in run 7, yet its outline scored only about 3% Dice. The inspector had to project a small visible section of a shortened screw into empty space. A modest error in direction moved most of the prediction away from the missing material.

We kept the chosen part, the estimated lengths and the width of the warning fixed. We tested whether learning to follow the middle of the visible shaft improved the projection.

## What the network learns

Take the first 96 healthy bags and turn the two detected parts in each image so that they lie horizontally. Sample thin slices across the shaft. Each slice contains 29 brightness measurements. Slide a window of 17 measurements across it. This gives 13 possible centers.

A small neural network learns to rank the middle window above its displaced neighbors. The labels come from the earlier detector's estimated directions. Incorrect estimates can introduce noisy training examples. A second method measures how well each slice resembles the median healthy brightness profile.

At inspection time we try directions up to 16 degrees on either side of the original estimate, in half-degree steps. The network scores each direction along the visible shaft. The median profile also allows a small sideways adjustment. The final method averages their estimates when the angles differ by less than six degrees. Otherwise it keeps the original estimate for that part.

The [implementation](normal_parts/shared_dense_axis.py) only revisits an existing warning if it can reproduce the entire original mask from the predicted endpoints. It requires a positive head score on each affected part. When checking a suspected duplicate, both length predictions must favor the same size. No test annotation enters these decisions.

## What changed on the 341 test bags?

Each pair shows seeds 42 and 7. Mean logical Dice gives each of the 137 logical photos equal weight. See [the full evaluation](shared_dense_axis.txt) for changed filenames and all metrics.

| Direction estimate | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|
| Previous | 80.574 / 78.477% | 95.342 / 95.199% |
| Median profile | 84.643 / 83.193% | 95.544 / 95.419% |
| Neural ranking | 84.127 / 81.272% | 95.512 / 95.327% |
| Average both | 85.030 / 83.212% | 95.562 / 95.422% |
| Require agreement | 85.369 / 83.416% | 95.584 / 95.427% |

The median profile alone passed 80% in both runs. The neural network alone scored lower. Requiring agreement with the network added 0.726 / 0.223 percentage points to the median profile's mean logical Dice.

The agreement rule improved 51 / 42 outlines and worsened 6 / 14. One changed mask per run still missed the defect completely. In run 7, bag 100 rose from 2.96% to 86.07%. Bag 097 suffered the largest loss in both runs, falling from 83.20% to 72.39 / 70.25%.

The number of logical hits stayed at 134 / 133. No healthy or physical prediction changed. Structural Dice therefore remains at 75.078 / 74.091%, below the 85% target for this experimental branch.

The angular search range, agreement cutoff and choice of cross section are hand-designed. Benchmark failures guided development, and the two runs share the same photos. This study concerns screw bags on the experimental inventory route. The main five-product inspector is unchanged.

## Reproduce

Run from the repository root with the vision dependencies installed. The evaluation refits the preceding rim, pair and tip checks on the two archived tint predictions.

```sh
python -m normal_parts.shared_dense_axis .artifacts/cross/screw_bag \
  42 shared_dense_tint_42.txt.xz 7 shared_dense_tint_7.txt.xz
python -m unittest tests.test_shared_dense_axis
```

To save the agreement masks, insert `--save-to /tmp` after the product folder.
Use an existing directory with unused filenames. The [seed 42](shared_dense_axis_42.txt.xz)
and [seed 7](shared_dense_axis_7.txt.xz) archives each contain all 341 predictions.
