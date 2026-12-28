# Learning how far a color warning should extend

The [previous detector](SITE_BEND_RIM.md) highlighted 114 of 1,259 marked pixels on a foreign part in screw bag 060. Only a small highlight triggered the warning. Filling the convex hull of each connected region raised Dice from 16.61% to just 17.67%. The missing outline extended beyond the warning in several directions.

## Training on healthy photos

We extracted 211 rough silhouettes by closing gaps between bright pixels within the learned inventory area on every fourth healthy training photo. These silhouettes can include overlapping parts. For each of 1,024 attempts we rotated and rescaled a sample, added an uneven tint and pasted it into a healthy crop. We kept examples with a nonempty simulated warning covering some of the inserted pixels.

A convolutional network receives brightness, two color differences and that partial warning. It predicts the entire pasted shape. At inspection, we average the predictions from four rotations after undoing the rotations. We keep all previously marked pixels.

## When to expand a warning

Unrestricted expansion also filled real holes and spread onto nearby objects. We measured 128 candidate pieces on the healthy validation set to define three successive checks.

1. For each piece, compute the mean of each color channel. The largest difference between channels reached 23.93 on healthy validation pieces. Require a warning with more than 1.5 times that spread and add pixels above 0.5 probability.
2. Require an average brightness above the upper quartile of the healthy pieces (147.64). This prevented enlargement of a reflection on healthy bag 081 in seed 42 and several markings on damaged parts.
3. For warnings smaller than the smallest validation piece (992 pixels), allow pixels above 0.1 probability. A small highlight can provide very little evidence for the rest of the outline.

These choices were informed by retrospective test errors. The cutout geometry, color multiplier, brightness quantile and probability thresholds are engineered. Real defect annotations did not enter fitting or calibration.

## Screw-bag replay

Each pair shows seeds 42 and 7. Pooled scores include healthy alarms.

| Cumulative step | Structural Dice (%) | Mean per damaged bag (%) |
|---|---:|---:|
| Previous | 82.64 / 83.19 | 77.54 / 78.19 |
| Color check | 82.90 / 83.65 | 77.99 / 78.85 |
| Brightness check | 82.99 / 83.68 | 78.00 / 78.92 |
| Small warning adjustment | **83.11 / 83.80** | **78.30 / 79.13** |

Only two final predictions changed per seed. Dice on 057 rose from 85.01% and 85.77% to 91.28% and 92.56%. On 060 it rose from 16.61% in both runs to 72.01% and 87.04%. All healthy and logical predictions stayed identical. The method requires an existing warning, so complete misses remained at two and one of 82 damaged bags. The large difference between runs on 060 and the small number of improved photos limit what we can conclude.

## Verification

Refitting from healthy images reproduced the network weights and all three mask variants pixel for pixel on each of 341 bags in both runs. The replay used saved upstream predictions and fitted inventory models. The other four products retain their earlier counts. The separate fresh five-product verification through the shortfall stage predates this experiment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --tinted
python -m unittest tests.test_site_tinted
```

Compare `bend_full`, `tinted_color`, `tinted_bright` and `tinted_partial`.
