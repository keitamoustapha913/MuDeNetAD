# Learning a repeated mix from healthy photos

The [exchange experiment](MOVING_EVIDENCE.md) asked a network to detect random substitutions. Replacing an item with another of the same kind can preserve a healthy combination. We tested whether learning directly from intact sets could avoid that ambiguity.

Only screw bags passed the previous repeated patch search across five products. We reuse its strongest four crops per photo and the same rotation and reflection averaged input. No part names or type counts are supplied. The search, crop processing and choice of eight available outputs remain engineered.

## What changes during learning?

The encoder gives each crop eight weights that add to one. The loss penalizes variation in the eight totals between photos and rewards differences between crops within each photo. Assigning every crop the same weights earns no reward. We subtract the summed within-photo variance averaged over photos from the summed variance of photo totals. At inference we measure half the absolute differences from the mean training totals, summed over all eight outputs. A warning must exceed the highest healthy validation score.

Both seeds assigned two items each to two groups on all 360 training photos and 59 of 60 healthy validation photos. No component annotations establish what those groups mean. Keeping the same crops but randomly regrouping them before fitting produced diffuse weights with no consistent rounded inventory. On the [synthetic substitution probe](moving_exchange.py), intact training scored 73.67% and 73.75% against 47.45% and 43.23% for shuffled training. This comparison tests whether the actual grouping matters. The earlier exchange model also used a different scoring head.

## What changed on real bags?

All methods use the same broad training footprint for every alert. We also tested the [previous confidence rule](OBJECT_QUANTITY.md), requiring the weakest gap between the top two weights to reach the tenth percentile on training bags. The last row accepts either a confident mixture warning or the earlier confirmed shortage.

| Method | Logical photos touched out of 137 | Healthy alerts out of 122 | Logical Dice | Mean logical Dice per photo | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Synthetic exchange, seed 42 / 7 | 0 / 3 | 0 / 1 | 0 / 0.20% | 0 / 0.09% | 0 / 0.20% |
| Confirmed shortage alone | 12 | 0 | 28.71% | 7.02% | 27.51% |
| Learned mix alone | 32 | 1 | 53.20% | 16.59% | 50.41% |
| With confidence check | 29 | 0 | 49.63% | 14.83% | 47.41% |
| With confidence and shortages | 38 | 0 | 61.04% | 20.10% | 58.54% |

Both seeds reproduced the last four rows. With shuffled mix training the last row reached only 30.06% and 28.33% logical Dice. The broad region still touched three physically damaged bags in the intact combined check. Overlap does not establish a correct diagnosis. The 99 remaining logical misses and low per-photo score show how much this experiment leaves unresolved. It has no separate physical detector and does not change the [hybrid results](FIVE_PRODUCT_PROGRESS.md). This is a retrospective comparison on the same development photos.

## Reproduce

Use the directories in [the setup guide](LIVE_INVENTORY.md) and the committed [earlier experiment records](MOVING_EVIDENCE.md). Two independent feature extractions and fits reproduced the same saved values. The audit prints product, seed and shuffle flag, method, logical and structural overlap counts, healthy alerts, pooled and mean logical Dice and pooled combined Dice.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_balance_check .artifacts/cross/screw_bag | cmp - moving_balance_results.txt
python -B -m moving_balance_audit
python -B -m unittest tests.test_moving_balance tests.test_moving_evidence
```
