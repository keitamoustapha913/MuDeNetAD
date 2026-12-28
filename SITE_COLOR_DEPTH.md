# Can one network learn how to use brightness?

The [previous comparison](SITE_COLOR_SELECTION.md) selected between two frozen networks for each tracked region. We removed selection and the transformations that explicitly represented clipping and positive contrast. One network per experimental condition now receives surrounding color spread, surrounding brightness and central brightness directly. Its weights are shared by both tracked frames and the narrow strip. The trackers, calibration, agreement with local measurements and outlines remain unchanged.

## Matched training budgets

We took the same 277,248 healthy samples from breakfast boxes, screw bags and pushpins as in [the transfer experiment](SITE_COLOR_TRANSFER.md). We compared one hidden layer of 24 units with two hidden layers of 24 and 16 units. Each network trained with 900 AdamW updates on batches of 1,024 samples. The direct target was the observed channel spread. The correction target subtracted the surrounding spread before training and added it back at inference. The two objectives within each depth used identical initial parameters and sample order. Different layer counts consume different numbers of random draws.

| Network | Recovered bottle marks | Recovered wire marks | Additional healthy alarms |
|---|---:|---:|---:|
| One layer, direct target | 1 | 0 | 1 |
| One layer, correction | 1 | 0 | 0 |
| Two layers, direct target | 1 | 0 | 0 |
| Two layers, correction | 2 | 2 | 0 |

Both seeds produced the same recovery counts. Only the combination of increased depth and correction training recovered all four marks. These are small retrospective comparisons. The shared network is still combined with the local comparison, which alone found both wire marks.

We refit the color stage using the previously fitted trackers, evaluated all 224 eligible empty masks per seed and retained the earlier records for other photos. All 15 pooled goals passed for every variant. On bottle 070 with the two-layer correction, 105 of 144 true pixels overlapped 109 predicted pixels, compared with 108 of 144 overlapping 114 predicted pixels. On bottle 072 seed 7 lost one overlapping pixel and one predicted pixel. No other counts changed from selection. The following sorted JSON count digests apply to `transfer_deep_delta`.

| Seed | SHA-256 |
|---|---|
| 42 | `96a4e2e33187cfb7c9970e6bd61a89e5cacb5da274e929959f3ab4e3e3f4ad7b` |
| 7 | `c8f73a6981a08a618c049f0f39a76f82a33e4d04e54ee143ed1ec5b7bd73c316` |

## Controlled edits

The same settings used for [selection](SITE_COLOR_SELECTION.md) gave the following results on edited healthy test photographs. Values show seeds 42 / 7. Mean Dice includes misses.

| Challenge | Selected hits | One shared network hits | One shared network mean Dice |
|---|---:|---:|---:|
| Upper frame, 94 | 71 / 80 | 82 / 80 | 86.26 / 84.14% |
| Lower frame, 93 | 88 / 88 | 88 / 88 | 89.35 / 89.35% |
| Wire halfway, 119 | 109 / 113 | 100 / 78 | 73.21 / 56.94% |
| Wire three quarters, 119 | 110 / 110 | 110 / 109 | 81.39 / 80.85% |
| All 425 edits | 378 / 391 | 380 / 355 | 81.92 / 76.74% |

The upper frame improved in one run and remained stable in the other. The halfway wire edits reveal a substantial sensitivity to initialization. This experiment remains an alternative to selection. Complete fresh verification through the new stage is pending.

## Removing the trackers

For each healthy image, choose the most colorful central eight-by-eight region among eight randomly placed 64-pixel square crops. Measure each crop's maximum predicted spread shortfall over its interior 44-pixel square. Set the threshold to the 95th percentile of healthy validation maxima separately per collection and model. Apply it to every interior pixel of each healthy test crop and repeat after bringing the channels of a central disk of radius four halfway or fully toward their mean. Only changed pixels count as truth. All four models use the same frozen weights across products for each seed. The direct baseline uses the local average alone. This diagnostic omits agreement and outline tracing.

| Collection | Healthy alarms, deep correction | Full edit hits, deep correction | Mean Dice, deep correction | Mean Dice, direct baseline |
|---|---:|---:|---:|---:|
| Bottles, 94 | 4 / 1 | 77 / 77 | 69.97 / 70.00% | 22.94% |
| Boxes, 102 | 12 / 12 | 102 / 102 | 87.39 / 86.49% | 71.75% |
| Bags, 122 | 11 / 11 | 0 / 0 | 0 / 0% | 1.10% |
| Pins, 138 | 3 / 3 | 75 / 75 | 32.00 / 32.38% | 10.16% |
| Connectors, 119 | 9 / 9 | 7 / 6 | 1.08 / 0.80% | 18.21% |

The strong numbers for tracked regions do not carry over to arbitrary locations. Healthy alarm rates also vary substantially across collections. These controls cover artificial color loss and say little about logical violations.

## Reproduction

```bash
python -m normal_parts.site_color_crops "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --sources "$BREAKFAST" "$BAGS" "$PINS"
python -m normal_parts.site_color_transfer_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --color-transfer
python -m unittest tests.test_site_color_crops tests.test_site_color_selection tests.test_site_color_transfer tests.test_site_cross_section tests.test_site_pallor tests.test_site_correspond_flags
```
