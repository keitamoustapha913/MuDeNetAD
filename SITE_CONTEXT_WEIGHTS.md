# Can one neural rule learn which other regions to trust?

The [whole-image texture check](SITE_GLOBAL_DENSITY.md) learns local appearance. It has no way to ask whether a normal-looking patch belongs with the rest of the product. Here we hide one region at a time and ask how well other parts of a healthy photo predict it.

## What transfers

The [model](normal_parts/site_context_weights.py) divides every image into a 16 by 16 grid. Each cell has six measurements, the mean and standard deviation of each color channel. For every cell, we exclude the surrounding five by five square. We choose eight distant cells with the greatest sum of squared cross-channel correlations after standardization with a scale floor of three. Each source independently predicts the hidden cell using regularized linear regression. A ninth candidate predicts the normal average for that position.

Each collection uses its own healthy photos to estimate these relationships. The first training photos in sorted order, excluding the last 96, fit the relationships. The next 48 measure how well each predictor works on new healthy examples. For each channel, a neural network reads squared error, absolute error and prediction energy from both groups plus an indicator for the position-only candidate. It assigns weights that sum to one over candidates.

In each fold, the network learns from the final 48 healthy training photos of each of the **other four** collections. It alternates collections for 300 updates, sampling 64 target positions per step. No product name or component coordinates enter the network. The weights depend on past reliability and remain fixed during inspection. We rotate the excluded collection through all five products.

## Prediction on healthy validation images

Lower mean squared error is better. The strongest single source is the one with the highest correlation score. The uniform control averages the eight distant predictions. The last column pairs a target with predictions from the preceding validation photo, wrapping around at the start.

| Product | Position only | Strongest source | Uniform | Learned 42 / 7 | Shifted 42 / 7 |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 0.500 | 0.188 | 0.181 | 0.143 / 0.143 | 0.770 / 0.769 |
| Breakfast box | 1.323 | 1.016 | 0.996 | 0.950 / 0.950 | 1.310 / 1.311 |
| Screw bag | 0.768 | 0.637 | 0.626 | 0.593 / 0.594 | 0.859 / 0.857 |
| Splicing connectors | 1.005 | 0.713 | 0.693 | 0.616 / 0.613 | 1.311 / 1.304 |
| Pushpins | 1.027 | 0.852 | 0.843 | 0.803 / 0.804 | 1.188 / 1.185 |

The learned weighting reduced healthy prediction error relative to all three controls on all five products at both seeds. The shifted control lost the advantage. This establishes that the network exploited relationships within photos. Shared lighting and backgrounds could contribute. The grid cells have no semantic identities.

## Where localization still fails

Before applying a threshold we examined whether the highest normalized error cell touched the logical annotation. This is a lenient test because even one shared pixel counts. At seed 42 the learned prediction put the peak on the annotation in 119 of 142 bottles, 53 of 83 boxes, 41 of 137 bags, 68 of 108 connectors and 36 of 91 pin trays. The position-only counts were 107, 55, 47, 73 and 32. The overall difference was only 317 versus 314 of 561.

We then averaged the root mean squared error over different window widths and squared the result. For each cell we divide by mean validation error with a floor of 0.05. During calibration we exclude the photo being scored from that mean. Each method and width uses its largest healthy validation score as the alarm threshold. The vote requires three of five widths to agree. Each positive cell marks its whole area. The 575 healthy test images contribute false positives to pooled Dice.

| Width | Position pooled Dice (%) | Learned pooled Dice (%) | Learned mean Dice (%) | Logical hits | Healthy alarms |
|---|---:|---:|---:|---:|---:|
| 1 | 7.195 | 7.478 / 7.445 | 3.575 / 3.527 | 75 / 75 | 16 / 15 |
| 3 | 11.785 | 11.360 / 11.399 | 4.589 / 4.597 | 65 / 65 | 6 / 7 |
| 5 | 15.463 | 18.000 / 17.994 | 7.128 / 7.090 | 77 / 76 | 4 / 4 |
| 7 | 15.689 | 21.988 / 21.987 | 7.656 / 7.656 | 92 / 92 | 10 / 10 |
| 9 | 17.948 | 24.879 / 24.837 | 7.598 / 7.576 | 96 / 95 | 14 / 14 |
| Vote | 14.572 | 17.762 / 17.741 | 6.825 / 6.781 | 74 / 73 | 2 / 2 |

At width seven the strongest single predictor reached 20.264% pooled Dice and uniform averaging reached 19.604%. Both learned runs missed every logical screw bag at that width. The baseline location of a particular cell says little about a freely moving component. A useful next comparison is to predict a component from the remaining set of detected objects, so the model can represent missing and repeated objects without relying on fixed positions.

A fresh run from disk matched the in-memory aggregate results to the reported precision for all five widths and the vote. The in-memory check also verified test annotation areas against the previous audit. We explored widths after inspecting benchmark results. These are standalone development results. They leave the stronger five-product detector unchanged.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the indicated order, since training alternates collections.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_context_weights_check "${roots[@]}"
python -m unittest discover -s tests -p test_site_context_weights.py
```

The [runner](normal_parts/site_context_weights_check.py) prints prediction error, shifted error and peak hits, then pooled Dice, mean Dice, hits and healthy alarms for each width. Columns are position, strongest, uniform, learned 42 and learned 7.
