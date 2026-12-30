# Deciding when to keep a logical anomaly mask

The [repair experiment](CONTEXT_REPAIR.md) produced useful masks on images that failed its alarm threshold. We asked whether a group of unusual cells gives a better alarm signal than the strongest cell alone.

## What stays fixed

The plain network from the earlier study predicts a 16 × 16 response map. It was trained on the other four products for each target. The target supplies a linear predictor fitted on its normal images. A proposal keeps all interpolated pixels above half the maximum grid response. The [audit](normal_parts/context_pool_results.py) verifies the grid peak, target area, proposal area and overlap against the earlier records for all 1,568 real images and 575 simulated exchanges at both seeds.

We test each alarm rule against its highest score on the target's normal validation images. A test score must strictly exceed that cutoff. Once accepted, the entire proposal is kept. The earlier study required a pixel in the interpolated map to pass the cutoff. Interpolation can lower a sharp peak. Using the grid maximum directly accepts 15 extra logical images at seed 7 and none at seed 42. It also flags 2 / 6 more clean images. All comparisons below use the grid for the alarm decision.

## What the network learns

The [alarm model](normal_parts/context_pool.py) receives eight measurements. These are the peak, the highest average over a 3 × 3, 5 × 5 or 9 × 9 square, the whole map average and the averages of the best 9, 25 or 81 cells anywhere. These last three measurements ignore whether the cells are neighbors.

For each target product we fit the linear predictor on the first two thirds of its normal training images. The remaining third supplies clean queries and four synthetic exchanges per query. Each exchange replaces a rectangle with measurements from another normal image at the same location. The label is the proposal's Dice against the exchanged rectangle on the grid. Clean images receive zero. We compare two objectives.

- **Quality regression** trains a small neural network to predict the label directly.
- **Ranking** learns nonnegative weights summing to one. Each measurement is standardized using clean training queries, then compressed with the inverse hyperbolic sine. The model learns to rank each exchange above clean queries, giving more weight to exchanges with better masks. Increasing any measurement cannot lower the score.

The unordered controls remove the three square averages. The uniform control uses equal weights for all eight measurements. Target validation data sets the cutoff only. At evaluation the linear predictor uses all normal training images.

## Results

Pairs show seeds 42 / 7. Mean logical Dice averages over 561 defective images, counting rejected images as zero. AUROC compares logical and clean image scores within each product and averages equally across products. Clean alarms are out of 575.

| Decision | Image AUROC | Mean logical Dice | Clean alarms |
|---|---:|---:|---:|
| Peak | 69.38 / 70.58 | 11.87 / 11.46 | 18 / 11 |
| 3 × 3 square | 70.75 / 67.92 | 12.59 / 11.03 | 14 / 14 |
| 5 × 5 square | 72.55 / 71.35 | 12.90 / 11.45 | 21 / 18 |
| 9 × 9 square | 73.14 / 73.69 | 12.93 / 12.67 | 15 / 13 |
| Top 81 cells anywhere | 72.57 / 72.97 | 12.58 / 10.43 | 13 / 10 |
| Whole map | 72.64 / 73.47 | 12.10 / 11.80 | 7 / 10 |
| Quality regression | 71.26 / 69.92 | 10.78 / 9.61 | 13 / 11 |
| Uniform weights | 72.19 / 73.42 | 12.61 / 12.08 | 18 / 14 |
| Ranking without square averages | 71.93 / 73.28 | 11.78 / 11.96 | 11 / 10 |
| Ranking with square averages | 72.83 / 74.12 | 12.84 / 13.00 | 8 / 15 |

Ranking with square averages improved logical Dice over the peak, the uniform mixture and the unordered ranking control at both seeds. The fixed 9 × 9 square came close and did better at seed 42. The number of rejected logical proposals with at least 50% Dice fell from 43 / 71 to 36 / 62. Structural mean Dice fell from 4.40% / 4.38% to 3.98% / 3.35%.

### Does the improvement depend on more false alarms?

As a separate retrospective diagnostic we set a cutoff using the highest or second-highest clean **test** score for each product. This allows zero or at most one clean alarm per product. These cutoffs are unavailable during inspection and were excluded from the validation results above.

| Clean alarm budget per product | Peak Dice | Ranking Dice |
|---|---:|---:|
| Zero | 9.97 / 10.80 | 10.71 / 11.83 |
| One | 11.64 / 12.07 | 12.22 / 13.44 |

### Which products benefited?

| Product | Peak mean logical Dice | Ranking mean logical Dice |
|---|---:|---:|
| Juice bottle | 29.64 / 26.75 | 29.78 / 28.42 |
| Breakfast box | 18.10 / 14.01 | 17.25 / 12.52 |
| Screw bag | 0.85 / 2.19 | 0.00 / 0.62 |
| Pushpins | 0.36 / 1.47 | 5.36 / 7.12 |
| Splicing connectors | 7.39 / 9.58 | 9.76 / 13.74 |

Ranking put about 74% / 72% of its weight on 5 × 5 squares for pushpins. On screw bags it found overlap on only 0 / 1 of 137 logical defects. A rectangular exchange does not directly teach the model whether a bag has the right number of freely moving objects. This remains a major limitation of the shared grid approach. The full detector is unchanged.

## Reproduction

The [collector](normal_parts/context_pool_check.py) trains both seeds. Two complete runs produced byte-identical [records](normal_parts_context_pool_results.json.xz). The study uses an existing development benchmark and does not establish blind generalization.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.context_pool_check "${roots[@]}" | cmp - <(xz -dc normal_parts_context_pool_results.json.xz)
python -m normal_parts.context_pool_results
python -m unittest tests.test_context_pool tests.test_context_repair tests.test_distant_prediction tests.test_grid_context tests.test_set_context
```
