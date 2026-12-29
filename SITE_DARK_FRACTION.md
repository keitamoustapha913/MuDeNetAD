# Several small dark objects in one material

The [oriented mark detector](SITE_ORIENTED_MARK.md) still missed breakfast box 028. Four dark pieces lay among similarly colored food. A single dark pixel also appears in many healthy photos. The important difference was how much of the material looked unusually dark at the same time.

## Measuring the darkest fraction

Within each discovered material, average the three color channels separately over 17 by 17 pixels, then use the brightest of those channels at each sample. Compute the mean of the lowest 1% of these values on a quarter-resolution grid. Trigger only below the lowest corresponding mean on healthy training and validation images, and only when earlier stages produced no warning.

On 028 this mean was 33.78. The healthy minima were 38.49 and 38.56 for seeds 42 and 7. We chose the statistic after examining the benchmark failure. Its spatial scale, fraction and alarm rule are engineered.

## Learning the outline

For the neural option, sample 512 healthy crops from the discovered regions. Add dark ellipses with varying size, orientation, blur and noise to about 80% of them. A convolutional network learns the changed pixels from local brightness relative to the material limit, color spread and four neighborhood averages. It can mark disconnected areas. The direct comparison marks pixels in the same region whose brightest channel is below 1.2 times the limit.

| Outline on 028 | Predicted pixels | Overlap with 2,078 annotated pixels | Dice |
|---|---:|---:|---:|
| Direct, seed 42 | 2,538 | 1,833 | 79.42% |
| Learned, seed 42 | 2,028 | 1,746 | 85.05% |
| Direct, seed 7 | 2,551 | 1,840 | 79.50% |
| Learned, seed 7 | 2,093 | 1,787 | 85.69% |

The neural model missed a few more defective pixels but substantially reduced excess area. Only 028 changed in the [paired replay](site_dark_fraction_counts.csv). Repeating the final implementation with the same discovered regions reproduced the weights and reviewed masks exactly at each seed. The exploratory version used a different channel layout in its averaging operation and gave slightly different floating point limits and weights, with identical pixel counts on 028.

Use `--dark-fraction learned` or `--dark-fraction direct` in the [shared command](SITE_INVENTORY_TOTALS.md#reproduction). This is one recovered example. The replay does not establish how the detector performs on new products.

## Fresh runs

Fresh fits at seeds 42 and 7 of the full inventory pipeline through the learned dark fraction check reproduced all 550 archived rows (275 per seed). Each photo identifier occurred once per seed and the predicted, annotated and overlapping pixel counts agreed exactly. This checks counts, which do not by themselves prove pixelwise mask identity.
