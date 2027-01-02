# Can distant parts of a photo predict what belongs in a patch?

Imagine hiding a square of the fruit label and asking which other squares help predict its color. A patch of liquid might be useful even if it is far away. Two patches of the same background might also change together simply because the lighting changed. The experiment asks whether accurate predictions on healthy images translate to good defect outlines.

## Method

The [model](normal_parts/shared_witness.py) trains separately for each collection with identical settings. It uses no product names, part coordinates or anomaly labels. Each image supplies a 24 by 24 grid with mean and standard deviation for each color channel. For every measurement, the first half of the sorted healthy training photos determines the typical value and its spread (minimum three intensity levels). The model selects eight sites with the strongest absolute correlation for that channel, excluding the target and its surrounding two-cell rim. A negative correlation reverses the direction of a vote.

We compare three predictions of the standardized measurement.

* **Local** predicts the site's training mean.
* **Average** takes the mean of the eight distant measurements multiplied by their signed correlations.
* **Learned** uses a small neural network shared across sites and channels. The second half of the healthy training set teaches it to predict from the mean, median, spread and strongest site's vote plus the mean and maximum absolute correlations.

The score averages squared errors over channels and a three-by-three neighborhood. Each method divides by its own healthy validation mean at each site (floor 0.1). An alarm requires exceeding the 95th percentile of healthy validation photo maxima. On those photos, we highlight cells above a quarter of that limit and above their normal mean. The lower bound prevents a uniform healthy background from being highlighted when one cell is extreme. Nearest-neighbor resizing returns the mask to the evaluation resolution.

The [report](shared_witness_results.txt) lists healthy validation mean squared error, then pooled logical Dice, logical photos touched, pooled structural Dice, damaged photos touched, combined Dice, healthy alarms and mean structural Dice per damaged photo. A touch requires at least one correct pixel. Pooled scores include healthy false positives. Seeds 42 and 7 change the network training only.

## Results across 1,568 photos

The network gave the lowest healthy prediction error on every product in both runs. For anomaly localization, the ordering changed. Each pair below gives seeds 42 and 7.

| Product | Local logical Dice | Average logical Dice | Learned logical Dice | Learned structural Dice | Learned combined Dice |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 31.38% | 47.81% | 45.73 / 46.24% | 24.38 / 24.62% | 42.67 / 43.09% |
| Breakfast box | 53.55% | 55.08% | 53.03 / 53.56% | 18.53 / 18.34% | 46.72 / 47.09% |
| Screw bag | 1.39% | 1.38% | 1.31 / 1.26% | 3.32 / 3.52% | 1.60 / 1.56% |
| Pushpins | 3.17% | 2.87% | 3.80 / 3.67% | 0.69 / 0.65% | 2.81 / 2.69% |
| Splicing connectors | 28.39% | 18.37% | 13.23 / 13.25% | 5.12 / 5.25% | 12.92 / 12.96% |

| Prediction | Logical touches of 561 | Physical touches of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Local | 174 | 89 | 114 |
| Average | 198 | 98 | 96 |
| Learned | 200 / 200 | 111 / 111 | 101 / 103 |

For juice bottles the network touched 104 logical defects versus 71 locally. On connectors that fell from 25 to 15. A relationship that predicts normal variation can also explain away a defect. The counts alone cannot tell whether that happened or whether calibration suppressed a useful response. A useful next test would compare the same predictions before applying the alarm threshold and check where the highest scores fall.

This standalone experiment clears none of the target scores. The high healthy alarm counts also show that a percentile on validation photos does not guarantee the same rate on the test set. Fixed cells cannot explicitly follow a moving part. The shared inspector remains unchanged. These tests use a benchmark previously examined during development.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_witness_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_witness_results.txt -
```
