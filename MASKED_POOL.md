# Do distant regions help predict normal products?

The [controlled experiment](MASKED_POOL_CONTROL.md) showed that a model can learn a relationship between two changing patches. We fit the same network separately on healthy photographs for each product. The main inspector is unchanged.

## Hidden blocks

We summarize color, variation and fine detail in cells roughly 12 pixels wide. We standardize each feature at each position using training photographs. The model learns eight groups of positions by reconstructing hidden cells from visible cells. At evaluation each cell is predicted twice, hidden within alternating blocks three and seven cells wide. A control freezes both spatial weight matrices at their random initialization while training the decoder on the same batches.

The table reports percentage reduction in mean squared prediction error on healthy validation images relative to the training mean at each position. Higher values indicate better prediction.

| Product | Learned 42 | Learned 7 | Fixed random 42 |
|---|---:|---:|---:|
| Juice bottle | 47.69 | 47.53 | 5.96 |
| Breakfast box | 15.90 | 17.46 | 1.35 |
| Screw bag | 15.80 | 18.49 | 1.18 |
| Pushpins | 14.99 | 14.94 | 0.82 |
| Splicing connectors | 32.97 | 33.10 | 0.92 |

## Removing nearby information

Each cell joins the group with the highest output weight. We hide one entire group and optionally a two-cell band around it. The model predicts the hidden group using the remaining cells. On the 575 healthy test images, we compare the prediction to the original target and to the same group from the preceding image in filename order, wrapping at the beginning. This changes the pairing while keeping the observed set of target features fixed.

The following percentages use the two-cell band. We weight group errors by their number of cells before calculating the reduction. Each pair reports seeds 42 and 7.

| Product | Error reduction vs training mean | Error reduction vs exchanged target |
|---|---:|---:|
| Juice bottle | 25.65 / 34.04 | 46.18 / 48.97 |
| Breakfast box | −2.53 / 4.35 | 11.71 / 11.76 |
| Screw bag | 1.89 / 0.97 | 9.56 / 9.59 |
| Pushpins | 7.96 / 7.48 | 18.21 / 16.78 |
| Splicing connectors | 10.92 / 9.93 | 25.20 / 25.58 |

Bottles and connectors retained the strongest predictive relationships. On bottles at seed 42 the validation maximum for each group was exceeded by 16 genuine and 161 exchanged targets out of 752 group trials each. For screw bags the corresponding figures were 12 and 15 out of 976. These are repeated measurements on the same images. Swapping two normal targets can still yield a compatible combination. Color, lighting and alignment can also explain agreement across distant regions. The experiment cannot establish semantic component identities.

## Standalone localization

We divide each cell's reconstruction error by its validation mean with a floor of 0.1 and smooth the maps. A cell can exceed the global validation maximum or its whole group can exceed that group's maximum average. We take the union on the grid before resizing. The mean control predicts the training mean using the learned seed 42 groups. Products share the same fitting and scoring procedure.

| Product | Logical Dice 42 / 7 | Structural Dice 42 / 7 | Combined Dice 42 / 7 | Healthy alarms 42 / 7 | Mean control logical Dice |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 21.04 / 22.34 | 4.19 / 3.60 | 18.87 / 19.70 | 22 / 21 | 20.62 |
| Breakfast box | 33.76 / 33.39 | 11.81 / 16.36 | 29.78 / 30.68 | 15 / 13 | 34.43 |
| Screw bag | 4.95 / 5.37 | 1.36 / 1.41 | 4.57 / 4.89 | 62 / 65 | 4.19 |
| Pushpins | 4.96 / 5.17 | 0.28 / 0.27 | 2.93 / 2.96 | 87 / 87 | 4.55 |
| Splicing connectors | 49.82 / 42.59 | 2.99 / 2.79 | 46.10 / 37.95 | 22 / 19 | 56.62 |

All Dice values are pooled percentages including healthy predictions. Neither fit met any of the 15 targets. Better prediction on healthy images did not reliably improve localization. Fixed groups can contain disconnected regions and cannot follow freely moving objects. A useful next test is to let image content change the group assignments and measure how well the resulting groups preserve object identity when positions change.

## Reproduction

Use the five directories in [inventory setup](LIVE_INVENTORY.md). The [localization records](masked_pool_results.txt) include all nonempty prediction triples. The [exchange records](masked_exchange_results.txt) summarize each hidden group. The audits reconstruct localization metrics and check consistency of region areas, trial counts and controls. They cannot reconstruct neural predictions from summaries.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m masked_pool_check "$@" > /tmp/pool-rerun.txt
python -B -m masked_exchange_check "$@" > /tmp/exchange-rerun.txt
python -B -m masked_pool_audit five_fresh_42.txt /tmp/pool-rerun.txt
python -B -m masked_exchange_audit /tmp/pool-rerun.txt /tmp/exchange-rerun.txt
python -B -m unittest tests.test_masked_pool tests.test_masked_exchange
```
