# Can the right number of items still be the wrong mix?

Several missed breakfast boxes contained three fruits. Counting them could never distinguish two of one kind and one of another from three of a single kind. In other boxes a fruit was missing and the standalone detector highlighted the entire compartment.

## Learning from healthy groups

The [previous detector](SITE_ENCLOSURE.md) already finds recurring regions. For a learned compartment layout, we fit the [landmark detector](SITE_CROWD.md) on healthy images. Only breakfast boxes qualified in these collections. The detector found three recurring items. It estimates the strongest spare response from healthy examples.

We reuse the neural count objective from the mobile inventory experiments. Each item contributes color and texture measurements from its interior. The network learns a confident two-way split that keeps group counts stable across photographs. It receives neither fruit names nor the expected mix. The most common split was two and one. Both seeds recovered it on 61 of 62 healthy validation boxes. Randomly regrouping the items during training reduced agreement to 40.32% and 41.94%. The check requires a nontrivial split, at least 95% validation agreement and a better result than shuffled training.

When all expected items are present, we add their probabilities of belonging to one group. If the total differs from its expected count more than on any healthy training or validation box, we flag the compartment. We keep existing warnings there and leave excess counts alone. For a shortage with an existing warning covering over 90% of the compartment, we match the visible positions to the 20 closest healthy layouts. Locations supported by at least five missing-position estimates form the revised outline. Warnings outside the compartment remain intact.

## Breakfast-box results

Pairs give seeds 42 and 7. Pooled Dice includes false alarms on healthy photos.

| Check | Logical Dice (%) | Mean logical per photo (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 83 | Healthy alarms of 102 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 78.14 / 78.98 | 70.19 / 71.28 | 50.74 / 52.37 | 70.49 / 71.73 | 11 / 10 | 6 / 5 |
| Validation limit alone | 82.14 / 81.60 | 75.52 / 76.60 | 49.24 / 47.00 | 72.82 / 72.35 | 6 / 5 | 6 / 7 |
| All healthy examples | 82.14 / 81.15 | 75.52 / 74.35 | 50.74 / 52.37 | 73.55 / 73.41 | 6 / 7 | 6 / 5 |
| Also refine shortages | 83.87 / 82.85 | 77.05 / 75.87 | 50.74 / 52.37 | 74.53 / 74.40 | 6 / 7 | 6 / 5 |

The stricter cutoff protected physical predictions and healthy boxes but lost two recoveries in the second run. The cutoff is sensitive to individual training examples. On photo 062 the shortage outline improved from 34.7% to 83.3% and 82.9%. On 069 the first run slipped from 55.5% to 55.3%.

## Standalone logical localization across five collections

| Product | Pooled Dice (%) | Mean per defective photo (%) | Complete misses |
|---|---:|---:|---:|
| Juice bottle | 83.32 / 83.46 | 84.58 / 84.73 | 0 / 0 |
| Breakfast box | 83.87 / 82.85 | 77.05 / 75.87 | 6 / 7 |
| Screw bag | 93.22 / 92.89 | 66.20 / 66.55 | 7 / 6 |
| Pushpins | 91.97 / 91.98 | 87.47 / 87.58 | 0 / 0 |
| Splicing connectors | 92.83 / 92.80 | 74.40 / 74.42 | 15 / 14 |
| All | 89.53 / 89.24 | 77.49 / 77.46 | 28 / 27 |

Combined Dice reached 85.04% and 84.90%. Structural Dice remained 50.84% and 51.26%, with 217 and 216 complete misses. The two-way grouping objective, cutoffs and routing remain engineered. Benchmark errors informed the design. Transfer to unseen collections needs a blind evaluation.

## Verification

We used 351 healthy training boxes and 62 healthy validation boxes. We checked incoming mask counts against the previous experiment. Direct inference and replay with cached points agreed pixel for pixel on all three options across 275 photos and two seeds (1,650 comparisons). We retained the earlier counts for the other four products. The full pipeline command is below.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --assortment
python -m unittest tests.test_site_assortment
```
