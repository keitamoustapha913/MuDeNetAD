# Can healthy examples teach us when a space is too full?

A pin can move into an occupied space without changing the total number of pins. The [grayscale counter](SHARED_OCCURRENCES.md) proposed four patterns and repeated that count in just 15 of 69 healthy validation trays in each neural run. The [color grouping method](SHARED_MOBILE_SITES.md) found 15 groups in every one of 96 training and 69 validation trays. Only pushpins passed the requirement of at least two groups and perfect count agreement across both sets. This experiment evaluates localization only on those 310 test photos.

We kept the same neural map of positions for three checks. Each check marks an empty position in full and outlines the colored material in a crowded position with a one-pixel margin at half resolution.

* **Centers** counts the centers of colored groups in each position. One is expected.
* **Fixed** uses the earlier rule. The amount of color should be between half and one and a half times the training median for that position. The interval widens to include healthy extremes.
* **Learned** divides each amount by the corresponding position's median over healthy training and validation photos. The smallest and largest ratios seen anywhere set the shared limits. This removes the two fixed multipliers. It still assumes that the same relative range applies everywhere.

## Results on pushpins

Pairs give seeds 42 and 7. A hit means at least one correct pixel. Pooled scores include false alarms on healthy trays.

| Check | Logical Dice | Logical hits of 91 | Mean logical Dice per photo | Structural Dice | Structural hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|---:|---:|
| Centers | 83.867 / 83.745% | 77 / 77 | 69.036 / 68.952% | 15.674 / 15.790% | 7 / 7 | 0 / 0 |
| Fixed | 85.413 / 85.291% | 78 / 78 | 71.629 / 71.535% | 19.448 / 23.083% | 12 / 11 | 0 / 0 |
| Learned | 84.864 / 85.291% | 78 / 78 | 71.629 / 71.535% | 8.209 / 11.186% | 24 / 20 | 2 / 0 |

Measuring the amount of color improved logical Dice by about 1.55 percentage points over counting centers in each run using the earlier rule. Learning the limits preserved the mean logical score to three decimals. It flagged more damaged photos while drawing poorer outlines overall. A mostly empty space and a small broken part need different outlines. The shared inspector remains unchanged.

## Reproduction

Run from the repository root with each product folder containing train, validation, test and ground_truth. No saved model is required.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_limits \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_limits_results.txt) gives the modal count, training and validation agreement and eligibility. Score rows give seed, method, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean logical Dice per logical photo. Dice values are percentages. These comparisons reuse a benchmark examined during development.
