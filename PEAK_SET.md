# Learning a recurring inventory from good photos

A bag can contain four round parts and still have the wrong mix. This experiment asks whether keeping parts from the same photo together helps a network learn that mix. It runs separately from the [five-product detector](FIVE_PRODUCT_PROGRESS.md).

The same search tests 12 radii on every twelfth good training photo. At each radius, edges vote for likely centers. A candidate count qualifies for further study when the fifth percentile of the last retained vote score exceeds the 95th percentile of the next one. This found four centers on bags and fifteen on pushpin trays. The other three products had no clear gap.

The network sees brightness patterns around each center. It rewards confident assignments to two groups, similar group sizes overall and consistent counts per photo. These assumptions favor a balanced split. The model receives no part names. A control mixes parts from different photos during training.

On all 60 good validation bags, the strongest four candidates split two and two in both runs. The shuffled controls agreed with their usual counts on 29 and 34 photos. On pushpins the learned split was consistent on only 17 and 15 of 69 trays. Only bags passed the validation checks in both runs. The audit evaluates rejected splits too, to expose failure modes.

## Logical localization on 137 defective and 122 good bags

| Method | Pooled Dice | Mean per defective photo | Complete misses | Good photos flagged |
|---|---:|---:|---:|---:|
| Count alone | 33.17% | 12.39% | 110 | 2 |
| Mark surplus types | 34.07% | 14.08% | 89 | 2 |
| Include possible locations of missing types | 66.10% | 26.71% | 89 | 2 |
| Also learn which candidates are real, seed 42 | 66.80% | 26.72% | 88 | 1 |
| Same, seed 7 | 66.12% | 26.72% | 88 | 2 |

The first three rows agree across seeds. The second network learns to distinguish the strongest candidates from three weaker ones. It helped identify 23 of 110 logical cases with the expected initial total. Most of the pooled improvement came from marking a larger area on cases we already detected. We tried this after inspecting benchmark annotations for missing parts. A rectangle around normal positions instead of a convex hull scored 69.98% and 69.23% with the same 88 misses. This is retrospective evidence.

Forcing the learned presence and type checks on pushpins flagged 100 and 90 of 138 good trays. Results for several pushpin predictions also changed between the initial and expanded experiments, despite identical count-only results. All shared bag pixel counts were unchanged. Both archives are retained for comparison. No scores from this experiment replace the main results.

## Reproduction

Run from the repository root with the five dataset directories as arguments. Each directory should be named for its category and contain the usual train, validation, test and ground_truth folders.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.peak_set_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.peak_set_results
python -m unittest tests.test_peak_set
```

The check regenerates normal_parts_peak_set_full.xz. The report reads that archive and prints product, method, pooled and mean logical Dice, misses, good alarms, hits with the expected initial count, and total logical cases with that count. The earlier normal_parts_peak_set.xz contains only count, learned and shuffled comparisons.
