# Could a different threshold rescue piece selection?

The [piece graph](PIECE_GRAPH.md) rarely flagged real anomalies. Two explanations are possible. The validation cutoff may be too high, or the model may be assigning higher scores to normal regions than to damaged ones. We separated these problems using a diagnostic on all 993 defective photographs at seed 42.

**Every figure here uses the annotation to choose the best threshold separately for each photograph. These are diagnostic bounds, not detection results.** Healthy photographs have no role in this calculation. No thresholds or selections are exported for inference.

We rank connected pieces from most to least unusual and evaluate every prefix that ends at a change of score. Equal scores must enter together. We use nearest-neighbor grid projection so each pixel belongs to exactly one piece. The standalone detector uses a different resize rule. The last column allows arbitrary selection of pieces and must reproduce the [prior shape limit](GROUP_CAPACITY.md) for each image.

We test four neural scores. Geometry sees the piece's position, shape and appearance. Neighbors also sees adjacent classes and appearance. Matched training draws substitutions from the same learned appearance class. The residual control averages squared deviations from each cell's training mean, normalized by training standard deviation with a 0.01 floor. All variants use the same neural appearance segmentation.

## Logical mean Dice bounds (%)

| Product | Geometry | Neighbors | Matched geometry | Matched neighbors | Residual | Free selection |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 44.18 | 32.34 | 44.37 | 25.91 | 55.87 | 70.10 |
| Splicing connectors | 28.65 | 30.56 | 30.65 | 29.98 | 32.17 | 80.36 |
| Breakfast box | 43.46 | 42.88 | 45.92 | 40.69 | 49.53 | 79.72 |
| Screw bag | 30.83 | 28.70 | 31.04 | 25.61 | 39.47 | 67.66 |
| Pushpins | 24.09 | 33.16 | 24.67 | 25.08 | 29.81 | 75.09 |

## Structural mean Dice bounds (%)

| Product | Geometry | Neighbors | Matched geometry | Matched neighbors | Residual | Free selection |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 20.86 | 16.17 | 18.60 | 14.79 | 30.36 | 53.55 |
| Splicing connectors | 10.92 | 14.65 | 8.71 | 10.40 | 9.19 | 60.68 |
| Breakfast box | 24.88 | 21.30 | 19.89 | 19.14 | 28.63 | 62.69 |
| Screw bag | 16.25 | 11.03 | 15.92 | 12.68 | 12.24 | 57.56 |
| Pushpins | 6.53 | 6.91 | 4.15 | 8.77 | 7.24 | 43.29 |

On logical connector defects, an ideal selection could reach 80.36% mean Dice. Even choosing the threshold with the answer key, the strongest neural ranking reached only 30.65%. Across all five products the best neural logical ranking remained below 46% mean Dice. The residual control ranked logical defects better on four products. The exception was pushpins, where neighbor context helped.

The main problem is therefore which regions receive high scores. Changing the threshold alone leaves most of the gap. A model trained to recognize substitutions can still miss a missing component or a wrong count, because the visible pieces may all look individually plausible. A next test should explicitly predict *absent* regions from the remaining scene and test count violations independently of substitution detection.

## Reproduction

The [records](piece_ranking_results.txt) store six diagnostic values per defective image. The audit checks the unconstrained optimum against each of the 993 previously measured partitions, verifies the other bounds do not exceed it and recomputes means. Tests compare the prefix algorithm with exhaustive score thresholds. Pass the five directories from [inventory setup](LIVE_INVENTORY.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m piece_ranking "$@" > /tmp/region-ranking.txt
python -B -m piece_ranking_audit five_fresh_42.txt group_capacity_results.txt /tmp/region-ranking.txt
python -B -m unittest tests.test_piece_ranking tests.test_group_capacity
```
