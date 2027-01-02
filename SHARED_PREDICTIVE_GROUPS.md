# Which parts of a photo help explain each other?

Imagine covering one small square on a juice bottle. Could the inspector predict its color by looking elsewhere in the photo? A label and the liquid might change together even when they are far apart. A repeated reflection could also provide a clue.

We tested whether the same learning rule could find these connections on five different products without a list of parts or predefined inspection regions. **Learned groups predicted hidden measurements better than immediate neighbors on every product in both runs.** They also agreed across independent training sets more than shuffled groups did. This experiment does not identify what the groups represent.

## How we hid each square

We divide each view into 24 by 24 cells. Each cell has six measurements, the average and standard deviation of each color channel. We omit the earlier atlas feature that directly includes nearby cells. We measure how much each cell differs from its own healthy average, using the healthy standard deviation with a floor of 0.03.

Each location starts with random preferences over 36 groups. Two locations can support each other's predictions if they assign weight to the same groups. Training adjusts the preferences to reduce squared prediction error on the first 96 healthy photos. The model excludes the target cell's contribution to its prediction, including during training. It uses no coordinates to assign the groups. Their number and the image grid are fixed design choices.

The assignments are specific to locations and stay fixed across photos. Each collection learns its own weights. A group can connect distant locations or several different objects, and a moving object can pass through several groups. This limits the method's usefulness for counting loose objects.

## Prediction on 305 separate healthy photos

Each value is the percentage reduction in squared error compared with always predicting the location's usual appearance. A negative value means the prediction got worse. Each pair shows seeds 42 and 7. The fixed grid uses 36 equally sized squares. The neighbor comparison averages up to eight adjacent cells. The distant check removes all eight neighbors from the learned model without retraining.

| Product | Fixed grid | Neighbors | Learned groups | Distant only | Shuffled groups |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 24.95 | 37.81 | 67.04 / 64.65 | 63.70 / 60.02 | 4.30 / 3.68 |
| Breakfast box | 10.02 | 24.34 | 30.92 / 27.71 | 22.65 / 19.92 | −0.93 / −1.13 |
| Screw bag | 15.51 | 30.05 | 42.59 / 42.18 | 32.36 / 31.64 | −1.16 / −0.70 |
| Pushpins | 3.33 | 16.80 | 25.40 / 25.45 | 20.40 / 20.42 | −1.55 / −1.60 |
| Splicing connectors | 14.63 | 24.26 | 59.33 / 59.34 | 55.27 / 55.35 | 2.73 / 2.63 |

A separate [stability check](shared_predictive_stability.txt) split the 96 training photos into two disjoint groups of 48 using alternating filenames. We fit each half from a different random start, then compared the lists of peer weights for each cell using cosine similarity. This comparison is unaffected by group numbering. Average agreement ranged from 0.365 to 0.736 across products and runs. Randomly reassigning the second model's locations gave only 0.051 to 0.116. Pushpins had the lowest agreement.

## Can this locate real defects?

We tested the standalone model on all 1,568 benchmark photos. We first triggered an alarm when the largest cell error exceeded every healthy validation maximum. In that case we highlighted cells exceeding the 99.5th percentile of validation errors. The model often missed defects.

The second check measures each cell against its own 99th percentile of training errors, with a small floor. It groups touching cells above that level, including diagonal contacts. It sums the logarithms of the ratios within each group. Only regions exceeding the strongest healthy validation region receive a warning. This changed the calibration and aggregation together.

| Standalone method | Logical overlap out of 561 | Physical overlap out of 432 | Healthy alarms out of 575 |
|---|---:|---:|---:|
| Learned groups, peak | 41 / 50 | 11 / 12 | 26 / 34 |
| Learned groups, connected regions | 121 / 97 | 32 / 23 | 11 / 8 |
| Distant groups, connected regions | 134 / 100 | 44 / 25 | 13 / 9 |
| Usual appearance alone, connected regions | 126 / 126 | 37 / 37 | 12 / 12 |

Any correctly highlighted pixel counts as overlap. Even where ranking improved, the outlines remained coarse. For example, learned groups with connected regions reached only 24.37 / 25.00% logical Dice on bottles and 0.02 / 0.13% on screw bags. The simpler usual-appearance check found more defects overall than learned groups with the same connected rule. Predicting healthy variation and identifying the defective object are different tasks. A group can explain away an unusual change shared by all its members.

The [standalone inspector](normal_parts/shared_predictive_groups.py) therefore stays separate from the [main results](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results). Benchmark feedback influenced the scoring comparison. A useful next test would compare a group's total appearance against its healthy range as well as asking whether its members agree.

## Reproduction

The initial run used cached patch features. A second run read the original images and reproduced all 100 report rows exactly. Run from the repository root with the five collections in this order.

```bash
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -m normal_parts.shared_predictive_groups_report "$seed" "${roots[@]}" \
    | diff -u "shared_predictive_groups_${seed}.txt" -
done
python -m normal_parts.shared_predictive_stability "${roots[@]}" \
  | diff -u shared_predictive_stability.txt -
```

[Seed 42](shared_predictive_groups_42.txt) and [seed 7](shared_predictive_groups_7.txt) give seed, collection, method, validation error reduction, logical and structural image AUROC, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Scores are percentages. Methods ending in `_area` use the connected region check. Stability rows give seed, collection, observed agreement and shuffled agreement.
