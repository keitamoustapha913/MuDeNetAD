# Can the same network spot color loss on labels and wires?

The [frame experiment](SITE_PALLOR.md) trained one network for each of two moving labels. The [cross-section experiment](SITE_CROSS_SECTION.md) trained another on narrow connections. Here we replace all three color predictors with the same frozen network. We keep the original experiments as controls.

## What the network sees

For each training seed, collections with neither a tracked frame nor a traced link supply healthy training patches. In this experiment these were breakfast boxes, screw bags and pushpins, in that order. We used one random 64 by 64 crop per photo and 256 interior samples per crop, giving 277,248 training rows. The crop generator restarts at seed 13 for each collection. The 24-unit network sees no product ID or coordinates. It predicts the difference between the strongest and weakest color channels.

The other two collections supply healthy calibration images and their previously learned tracking models. Each frame uses a square neighborhood. Each strip uses the average of its opposite sides. Both provide surrounding color spread, surrounding brightness and a third input derived from the central brightness. The same weights run on every tracked view. The neural score and local comparison must agree at the same position. Only empty predictions after [grain](SITE_GRAIN.md) can change.

## Why restrict the third input?

A damaged patch may darken at the same time as it loses color. Revealing its brightness can let a predictor explain away the change. Conversely, a bright reflection on a healthy label can lose color through clipping. We tried four versions, recalibrating each on healthy target observations.

| Predictor | Center information | Prediction target |
|---|---|---|
| Full | Brightness | Color spread |
| Hidden | Constant zero | Color spread |
| Clip | Whether the smoothed maximum channel reaches full scale | Color spread |
| Residual | Same clipping indicator | Difference from surrounding spread |

Residual adds the surrounding spread back at prediction. Hiding the center applies only to the network's third input. The frame neighborhood includes the center and the downstream frame score still uses brightness. The strip measurement averages along the path.

## Retrospective comparison

The table counts changes from the same incoming masks for seeds 42 / 7. We evaluated 224 empty masks per seed across the two eligible products. A recovery needs overlap with annotated damage. Other products and earlier nonempty warnings retain their prior counts.

| Predictor | Recovered bottle marks | Recovered wire marks | Additional healthy alarms |
|---|---:|---:|---:|
| Full | 1 / 2 | 0 / 0 | 1 / 1 |
| Hidden | 2 / 2 | 2 / 2 | 1 / 1 |
| Clip | 1 / 2 | 2 / 2 | 0 / 0 |
| Residual | 2 / 2 | 2 / 2 | 0 / 0 |
| Three separate predictors | 2 / 2 | 2 / 2 | 0 / 0 |

Hiding brightness recovered wires 001 and 004. The clipping signal suppressed the 33-pixel alarm on healthy bottle 033. Bottle 072 was marginal for seed 42. The joint peak went from 0.996 times the healthy limit with Clip to 1.004 with Residual. This small margin makes the result sensitive to calibration.

| Photo | Annotated pixels | Correct pixels, 42 / 7 | Predicted pixels, 42 / 7 |
|---|---:|---:|---:|
| Bottle 070 | 144 | 108 / 108 | 114 / 114 |
| Bottle 072 | 310 | 269 / 270 | 275 / 276 |
| Connector 001 | 45 | 32 / 32 | 35 / 35 |
| Connector 004 | 53 | 42 / 42 | 43 / 43 |

The shared residual predictor changed counts relative to the separate predictors only on bottles 070 and 072 for seed 42 and bottle 070 for seed 7. Mean structural Dice per damaged bottle moved from 76.971% to 76.977% and from 77.032% to 77.040%. All 15 pooled targets still pass for both seeds. The evidence supports sharing the predictor. The difference in overall localization is negligible.

The benchmark informed the design, including the clipping ablation. The frame and strip samplers, agreement, outline tracing and healthy limits remain specific to the respective representations. These results do not establish blind generalization or a fully learned inspection system.

## Reproduction

Run in the specified order to preserve training sample order.

```bash
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --color-transfer
python -m unittest tests.test_site_color_transfer tests.test_site_cross_section tests.test_site_pallor tests.test_site_correspond_flags
```

The evaluator retains the original separate models and starts each transfer option from the same grain mask. These are replay digests for `transfer_residual` using [sorted JSON per-photo counts](SITE_EXPOSURE.md#fresh-five-product-verification). The replay reused the fitted trackers, refit the shared weights and healthy calibration and scored every eligible empty prediction. Complete fresh verification remains open.

| Seed | SHA-256 |
|---|---|
| 42 | `e390696ece3d6693c17eee8f5885e46a71b1877ffbd444b8a39f19e684ce4eaf` |
| 7 | `7ca23cdf4f19982aa1f5553f55525c1c69b4335da7aeab66f545cdbd181a2e91` |

## Do the four real marks represent the wider task?

We repeated the [label disk edits](SITE_PALLOR.md) and [thin wire edits](SITE_CROSS_SECTION.md) on good test photos with an empty incoming mask. Each entry gives the number of images with overlap and mean Dice including all misses, in seed order 42 / 7. These edits are controlled tests of sensitivity. They may change few pixels where the surface already has little color.

| Edit | Residual hits | Residual mean Dice | Separate predictors, hits |
|---|---:|---:|---:|
| Upper frame, 94 disks | 16 / 15 | 16.53 / 15.46% | 66 / 74 |
| Lower frame, 93 disks | 88 / 88 | 89.35 / 89.35% | 83 / 86 |
| Wire, 119 halfway edits | 113 / 108 | 84.13 / 80.45% | 114 / 114 |
| Wire, 119 three-quarter edits | 108 / 108 | 79.96 / 79.96% | 111 / 111 |

The real bottle recoveries both came from the lower frame. They concealed a severe loss of sensitivity on the upper frame. The controlled experiments are why the shared predictor remains optional. A useful next test would vary how often healthy pixels reach maximum brightness and check whether restricting the center information suppresses genuine color loss in those regions.

```bash
python -m normal_parts.site_color_transfer_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
```

## Checking the upper label failure

In the tracked healthy training frames, 20.42% of upper-label samples reached the maximum smoothed brightness. No lower-label sample reached that level. In the upper frame, full brightness recovered 69 / 72 edited disks, compared with 16 / 15 for the residual predictor. Direct comparison alone found 83 in both runs. The residual neural alarm alone found the same 16 / 15 as agreement, locating the loss of sensitivity before fusion. The different rates of clipping suggest a possible cause. The two frames also differ in texture and typical color spread.

We also reran the common fitting and scoring functions on the cached healthy images with the previously learned trackers. All four variants matched the per-photo counts of the separate replays at both seeds. The five-product audit confirmed 15 passes per seed for Residual. This check covers the new stage and leaves fresh end-to-end verification open.

As a sensitivity check, we halved the predicted residual before adding it back to the local average and recalibrated on healthy frames. Upper disk hits rose to 49 / 45 with mean Dice 51.40 / 47.17%. Lower disk hits stayed at 88 / 88. Healthy bottle 033 triggered again with 33 / 31 predicted pixels. We did not adopt this change. A fixed reduction traded false alarms for sensitivity.

The [validation selection experiment](SITE_COLOR_SELECTION.md) compares clipping with positive brightness contrast and measures the effect of choosing per view.

## Fresh end-to-end verification

A fresh five-product `--color-transfer` run from healthy training photographs completed at both seeds. The sorted per-photo pixel-count digests for full, hidden, clip, residual, positive, shallow, shallow_delta, deep, deep_delta and selected matched the separate replay records in all 20 comparisons. Selected reproduced residual. All 15 earlier controls from exposure through cross-section also matched their archived digests at both seeds. This closes the fresh-run check above. The digests verify predicted, annotated and overlapping counts per photo. They cannot establish pixel-for-pixel mask identity. The upper-label sensitivity limitation remains.
