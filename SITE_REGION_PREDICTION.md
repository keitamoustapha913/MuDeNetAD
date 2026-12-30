# Can each region predict what belongs in the others?

The [pair model](SITE_PAIR_IDENTITY.md) required two recurring lengths. This standalone experiment uses the same procedure on all five collections. The model learns separate weights from each product's normal training photos. It receives no product names, predefined region counts or coordinates. The benchmark informed the design, so these results measure retrospective performance.

## Region discovery and prediction

We start with [recurring connected regions](normal_parts/site_set_completion.py) on 128 by 128 images. The discovery search internally resizes these images to 256 by 192. We retain complete sets and align their centers across training photos by minimum total squared distance. Five rounds of matching and taking median centers define a reference layout. Each of 32 by 32 cells belongs to its nearest reference center, so even an empty area has an owner. The boundaries remain fixed during inspection. These regions can include unrelated items or moving backgrounds.

The [network](normal_parts/site_region_prediction.py) reads six values per cell, the means and standard deviations of three color channels over a disjoint four by four block. We standardize each value by its normal training mean and deviation with a scale floor of three. Inputs are clipped to four standard deviations. Each region contributes separately to an eight by eight grid of averages. A shared linear layer maps these values to 24 features. For every region, we sum the features of all other regions and apply a SiLU activation. Each cell has its own output weights predicting its six values. We use 160 AdamW updates with 24 photos per batch and smooth L1 loss.

The location control predicts the healthy average. A shuffled control rotates the inputs within each training batch while preserving targets. A third control uses equal-width vertical strips with the same region count, matching training and model size. All controls use the same test and validation images. The validation errors below measure mean squared error over standardized features. Lower is better. Pairs give seeds 42 and 7.

| Product | Complete sets / training photos | Regions | Location | Shuffled | Discovered | Strips |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottles | 321 / 335 | 2 | 0.475 | 0.484 / 0.473 | 0.202 / 0.199 | 0.195 / 0.195 |
| Breakfast boxes | 349 / 351 | 2 | 1.680 | 1.708 / 1.689 | 1.581 / 1.620 | 1.552 / 1.560 |
| Screw bags | 175 / 360 | 2 | 0.729 | 0.747 / 0.746 | 0.638 / 0.635 | 0.662 / 0.664 |
| Splicing connectors | 345 / 360 | 2 | 0.967 | 0.997 / 0.997 | 0.858 / 0.858 | 0.914 / 0.911 |
| Pushpins | 372 / 372 | 15 | 1.001 | 1.008 / 1.026 | 0.742 / 0.745 | 0.743 / 0.740 |

Other regions predict healthy appearances better than the location and shuffled controls in all ten comparisons. Discovered boundaries beat strips consistently only on bags and connectors. Shared illumination and camera changes may explain some of the predictability. These tests do not establish that the centers correspond to distinct semantic parts.

## Calibration and localization

For each cell and feature we divide prediction errors by their root mean square on healthy validation images, floored at 0.5. We take the norm across features, average over windows of widths one, three and seven, then divide each scale by its largest validation response. Any value above one starts a warning. The outline grows through connected locations above half the limit. These choices are engineered.

When an unusually large validation error contributes to its own denominator, it can suppress the maximum we use for calibration. In the leave-one-out comparison each validation error is scaled using only the other validation photos. Test errors always use the full validation reference.

| Calibration and predictor | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Defects touched / 993 | Healthy alerts / 575 |
|---|---:|---:|---:|---:|---:|---:|
| Inclusive, location | 28.332 | 3.423 | 22.489 | 9.797 | 341 | 165 |
| Inclusive, shuffled | 27.918 / 29.331 | 3.943 / 4.566 | 22.541 / 24.293 | 10.205 / 9.799 | 361 / 324 | 175 / 159 |
| Inclusive, discovered | 31.351 / 31.018 | 5.041 / 4.931 | 26.210 / 25.576 | 13.048 / 13.235 | 380 / 390 | 179 / 180 |
| Inclusive, strips | 30.407 / 32.400 | 4.207 / 5.212 | 25.100 / 26.983 | 12.606 / 12.744 | 374 / 368 | 190 / 176 |
| Leave-one-out, location | 32.618 | 3.376 | 27.923 | 8.313 | 184 | 49 |
| Leave-one-out, shuffled | 31.190 / 31.955 | 3.645 / 3.967 | 26.900 / 27.891 | 8.177 / 8.176 | 180 / 179 | 54 / 50 |
| Leave-one-out, discovered | 34.747 / 34.158 | 5.000 / 5.261 | 30.656 / 29.834 | 9.521 / 9.454 | 194 / 191 | 47 / 42 |
| Leave-one-out, strips | 34.832 / 35.318 | 4.535 / 4.682 | 30.450 / 30.820 | 9.224 / 9.429 | 187 / 194 | 39 / 39 |

The leave-one-out discovered model overlaps only 4 / 5 logical screw bags out of 137. A fixed partition cannot reliably follow objects that move independently. Pooled Dice improves after calibration but many small defects lose their warnings. This experiment does not replace the specialized inventory or the hybrid detector.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_region_prediction "${roots[@]}"
python -m unittest tests.test_site_region_prediction tests.test_site_set_completion tests.test_site_grid_resolution tests.test_site_transfer_residual
```

Rows follow the command's output order. Each group reports pooled Dice, mean Dice per defective photo, photos with any correct overlap and healthy alarms.

## Separating the effect of prediction from error scaling

Add `--scales` to the command. The first six columns alternate between the location control and the discovered-region network. Both use the same initial training standardization. The first pair takes the error norm directly. The next two pairs estimate a six-channel covariance at each position from normal training observations. They divide squared error along each principal direction by the corresponding variance plus the stated regularizer before taking the square root of the sum. This reduces the influence of correlated changes across color channels.

The last two columns instead scale network errors by the median absolute validation error times 1.4826 or by the square root of local mean squared validation error over a three by three window, both with a floor of 0.5. Both include each validation photo in its own scale. All variants retain the same validation maximum alarm rule and outline growth.

| Scale and predictor | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Defects touched / 993 | Healthy alerts / 575 |
|---|---:|---:|---:|---:|---:|---:|
| Direct, location | 32.947 | 5.145 | 28.972 | 8.114 | 176 | 35 |
| Direct, network | 34.960 / 35.086 | 6.228 / 6.976 | 31.510 / 31.659 | 9.237 / 9.229 | 178 / 170 | 33 / 29 |
| Covariance 0.1, location | 29.823 | 9.611 | 27.771 | 9.533 | 178 | 26 |
| Covariance 0.1, network | 30.609 / 30.221 | 9.946 / 9.520 | 28.498 / 28.185 | 10.319 / 10.101 | 185 / 179 | 22 / 24 |
| Covariance 0.01, location | 28.113 | 10.490 | 26.309 | 9.482 | 188 | 32 |
| Covariance 0.01, network | 29.054 / 29.108 | 10.872 / 10.799 | 27.251 / 27.273 | 10.029 / 10.024 | 191 / 189 | 31 / 30 |
| Median, network | 33.598 / 32.199 | 5.720 / 6.792 | 30.572 / 29.450 | 8.290 / 8.294 | 153 / 152 | 35 / 32 |
| Local, network | 34.359 / 34.308 | 5.790 / 6.260 | 29.355 / 29.172 | 11.201 / 11.113 | 269 / 268 | 92 / 93 |

For direct scores, prediction improved pooled logical Dice by 2.013 / 2.139 percentage points and reduced healthy alarms by 2 / 6. Yet it overlapped only 132 / 127 of 561 logical cases versus 130 for the location control. Much of the structural gain from covariance scaling was already present without the neural predictor. Neither a low average prediction error nor a high pooled score alone establishes reliable localization.

The main command ran from the original dataset roots and reproduced the prototype's pooled and mean scores and counts at the displayed precision. A separate refit of the scale comparison from cached image features and proposal masks reproduced the prototype's predicted areas, reference areas and overlaps for each of 1,568 photographs, eight methods and both seeds.
