# Which of two possible locations has unusual color?

On screw bag 045 the [previous detector](SITE_APERTURE.md) marked the discolored part and a second location with normal color. This was the second largest structural error by pixel count at seed 42 and the fourth largest at seed 7. A single average color ignores the way reflections change with brightness.

## Learning from healthy photos

The optional `--color-choice` model learns how two color differences vary with brightness. A small neural network predicts their means, scales and correlation from the average of the three channels. Training minimizes Gaussian negative log likelihood on pixels sampled every nine rows and columns from the 360 healthy training photos. At inference we use a table of network predictions for 256 brightness levels.

We average squared standardized color deviations over each proposed region. For comparison, we measure the highest average over square windows in each of 60 healthy validation photos. We interpolate the 90th percentile of these maxima by the square root of the proposed area. Only two separate regions within the calibrated size range qualify. We keep one alone when only it exceeds its limit and the other has mean squared deviation at most two, the expected value under the fitted two-dimensional model. These decision rules are engineered.

## Paired replay

We refit both models and reproduced the exploratory prediction tables exactly. We applied the check to the 341 saved upstream predictions per seed. Only 045 changed. It lost 2,100 and 1,641 false pixels respectively, with no change in correct pixels. This improved precision on one known defect. No missed photo was recovered.

| Screw bag metric | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Pooled structural Dice | 80.762 → 81.344% | 81.928 → 82.387% |
| Mean structural Dice per damaged photo | 73.495 → 73.902% | 73.610 → 73.961% |
| Combined Dice | 88.840 → 88.854% | 90.106 → 90.116% |

The 80th, 85th and 90th percentiles gave the same decisions. The 95th changed only seed 42 and the maximum changed neither. A simpler control using empirical covariance in 16 brightness bins with unit diagonal regularization made the same correction at the 90th percentile. These data support using brightness-dependent color evidence. They do not establish an advantage for the neural estimator. Test errors informed this comparison.

## Synthetic check

For each healthy validation photo we supplied two 32-pixel squares as hypothetical warnings. We added a constant to one channel of the left square, clipping at 255 and cycling through blue, green and red. With NumPy default_rng(42), draw x then y for each square from left to right. Draw x between 32 and 64 pixels inside the corresponding half-image edges and y from 64 to image height minus 96, using exclusive upper bounds. Reset the generator per condition.

| Channel increase | Correct selections out of 60, seed 42 / 7 |
|---|---:|
| 0 | 0 / 0 selections |
| 10 | 27 / 24 |
| 20 | 39 / 40 |
| 40 | 43 / 43 |

The check never selected the untouched region alone. It retained both regions whenever undecided. These validation photos also calibrated the cutoff, so this is a diagnostic only. See the [five-product totals](SITE_INVENTORY_TOTALS.md) for the complete evaluation command and pixel accounting.
