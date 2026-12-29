# How much of an extra object belongs in the warning?

The [stable cell network](SITE_STABLE_CELLS.md) can recognize overfilled compartments at 96 by 96 pixels. Resizing the warning to the original working resolution leaves blocky edges around the plastic bodies and often drops the thin metal tips. We tested whether training on healthy photographs could recover the outline.

## Training on ordinary components

The [outline experiment](normal_parts/site_cell_outline.py) samples every fourth training image and every fourth pixel along each dimension. For each pixel it measures the brightest channel, the difference between brightest and darkest channels, and that difference divided by the brightest channel.

Otsu thresholding separates bright cores from darker pixels. A second split on the darker group estimates a background cutoff. Among pixels above this cutoff and below the first color spread split we estimate spread and relative spread thresholds. On healthy pushpins the resulting limits were 47, 26 and 74/255. Pixels exceeding all three provide provisional foreground labels.

We draw 512 pairs of 48 by 48 crops at matching locations in healthy photographs. About half the time we superimpose foreground from the second crop and merge the two provisional labels. The input receives random brightness changes and noise. A convolutional network learns to predict the original labels from the three color channels and their spread. The direct control applies the three learned thresholds without training the network.

Both methods preserve whole empty-cell warnings and keep only connected foreground touching the original warning inside partially marked cells. They skip predictions whose area changed after the cell detector. Area equality cannot establish identical masks.

The first version also reviewed logical photo 084. Its coarse mask combined empty compartments with a divider warning. The second run lost 0.28 Dice points because the half-strip in the adjacent cell was mistaken for excess material. We now leave masks containing any complete divider strip unchanged. This may also skip genuine simultaneous problems. The choice was informed by test failures.

## Pushpin results

Pairs show seeds 42 and 7. Both methods improved all 42 reviewed photos relative to the incoming [divider context stage](SITE_DIVIDER_CONTEXT.md). Neural outlines beat the direct control on 38 and 33 of the 42. The resolution change and provisional labels account for most of the improvement.

| Method | Mean Dice on 42 reviewed photos (%) | Mean logical Dice on all 91 (%) | Pooled logical Dice (%) |
|---|---:|---:|---:|
| Incoming | 82.057 / 82.057 | 87.008 / 86.851 | 91.984 / 91.973 |
| Direct color | 87.555 / 87.555 | 89.546 / 89.389 | 93.145 / 93.134 |
| Neural outline | 88.480 / 88.063 | 89.973 / 89.623 | 93.345 / 93.224 |

We reused upstream layouts and predictions, refit both outline networks from normal photos and verified class order, truth areas and overlap bounds for all three methods on 1,568 photographs per seed. Only pushpins supplied a stable layout. No healthy or structural predictions changed. All 15 pooled targets passed in both runs. The color features and requirement for a stable grid remain engineered. Generalization to unfamiliar products is untested.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --cell-outline
python -m unittest discover -s tests -p test_site_cell_outline.py
```
