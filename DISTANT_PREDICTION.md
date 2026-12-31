# What can distant regions tell us about a missing patch?

A label can be perfectly ordinary on its own and wrong for the liquid in a bottle. The [local decoder](RESPONSE_DECODER.md) has little information about such contradictions. This experiment asks whether normal photographs can teach the detector to predict a region without seeing that region or its immediate neighbors.

## How the experiment works

We reuse the [grid measurements](normal_parts/grid_context.py). Each photograph has 16 × 16 cells, each described by the mean and standard deviation of its three color channels. We hide one 4 × 4 block and a one-cell margin around it. A regularized linear model predicts the hidden block from the remaining cells. Repeating this sixteen times gives a prediction for every cell. Each predictor uses one of two disjoint halves of the normal reference collection. Both halves share the same position means and scales.

We compare three ways of using the two predictions.

1. **Linear** takes their average and measures the error against the observed feature.
2. **Reliability** uses a small neural network to adjust that average and predict the uncertainty of each feature. It sees the magnitude of the average and half the absolute difference between the two predictions. We train it on normal observations using Gaussian negative log likelihood. Separate controls apply only the adjustment or only the uncertainty.
3. **Exchange** learns to distinguish a correctly paired feature from a measurement drawn at the same location and channel on another normal photograph. The context prediction stays fixed. The network also sees how well that feature could be predicted on other normal examples. We estimate that association using a separate half of the training queries. The network gives each feature a score equal to the negative log probability of a correct pairing.

For each target product, both neural networks train on the other four products. Each source uses its first two thirds of normal training images as references and the final third as prediction queries. The target supplies its own normal training images for the linear models and association estimates, and normal validation photographs for calibration. This tests transfer of the scoring networks. It still requires normal examples of the target product.

The **spatial** control uses the normal mean at each position. The **shuffled** controls permute the target blocks across reference photographs before fitting the linear predictors. The appearance distribution of each block stays intact while the pairing with its surroundings changes. For the exchange control we hold the original association estimates fixed.

## Reading the results

We scale each squared error or squared exchange score by its normal validation mean with a floor of 0.04, then average the six channels. Each validation photograph is excluded from its own scale estimate. For test images the scale uses the full validation set.

- A **point hit** means the highest scoring cell's center is inside the annotation.
- **Proposal Dice** uses all interpolated pixels above half of the image's highest cell score.
- **Calibrated Dice** uses all interpolated pixels above the highest validation cell score for the product. Empty predictions on defective images contribute zero.
- Both Dice columns are percentages averaged over 561 logical images. Image AUROC compares logical and clean images within each product, then averages equally across products. Clean alarms count images out of 575.

## Results

Pairs show seeds 42 / 7. The spatial and linear controls are deterministic with fixed input order and shuffle seed.

| Method | Point hits | Image AUROC | Proposal Dice | Calibrated Dice | Clean alarms |
|---|---:|---:|---:|---:|---:|
| Spatial | 232 | 63.77 | 11.46 | 3.18 | 26 |
| Linear | 256 | 70.12 | 14.03 | 5.03 | 7 |
| Linear, shuffled | 222 | 63.95 | 11.38 | 3.02 | 25 |
| Reliability | 254 / 251 | 70.54 / 70.36 | 11.57 / 11.60 | 4.77 / 4.47 | 10 / 9 |
| Reliability, shuffled | 210 / 210 | 61.90 / 61.86 | 8.08 / 8.11 | 1.28 / 1.18 | 23 / 22 |
| Adjustment only | 255 / 253 | 69.99 / 69.94 | 14.15 / 14.16 | 5.27 / 4.96 | 8 / 8 |
| Uncertainty only | 257 / 258 | 70.46 / 70.42 | 11.55 / 11.56 | 4.83 / 4.57 | 9 / 9 |
| Exchange | 200 / 202 | 72.00 / 71.51 | 9.79 / 9.65 | 3.35 / 3.72 | 6 / 6 |
| Exchange, shuffled | 97 / 108 | 60.53 / 61.43 | 4.61 / 5.27 | 1.07 / 1.63 | 15 / 26 |

The intact context improved the three predictors over their respective shuffled controls on every aggregate measure shown. The linear model gained 24 point hits over spatial prediction, of which 20 came from juice bottles. The earlier checkerboard predictor reached 276 / 262 point hits with access to neighboring cells. These results establish a useful signal across the gap, while leaving room for closer context.

The uncertainty term was the main source of the reliability model's lower proposal Dice. Keeping only the learned adjustment slightly improved proposal Dice over the linear model at both seeds. The calibrated gain did not repeat at seed 7.

### Why image ranking can mislead

| Product | Logical images | Linear point hits | Exchange point hits |
|---|---:|---:|---:|
| Juice bottle | 142 | 109 | 110 / 110 |
| Breakfast box | 83 | 46 | 11 / 19 |
| Screw bag | 137 | 21 | 25 / 22 |
| Pushpins | 91 | 24 | 14 / 12 |
| Splicing connectors | 108 | 56 | 40 / 39 |

The exchange classifier gave the highest average image AUROC but lost 56 / 54 point hits against the linear predictor. In a mismatched pair, a wrong component can also make a correct component look surprising. This is one possible explanation for the gap. These measurements do not identify which member caused the conflict. A useful next test would compare how well each candidate explains the remaining photograph after correcting that candidate.

These are standalone, retrospective results. The fixed grid and linear prediction are engineered, and exchanging individual measurements does not simulate every logical defect. All five products contributed normal data to their own predictors. We kept the full detector unchanged.

## Reproduction

The [collector](normal_parts/distant_prediction_check.py) fits both seeds. The [audit](normal_parts/distant_prediction_results.py) checks image coverage and target areas against the previous study and recomputes the metrics from [per-image records](normal_parts_distant_prediction_results.json.xz). Two complete runs produced byte-identical records.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.distant_prediction_check "${roots[@]}" | cmp - <(xz -dc normal_parts_distant_prediction_results.json.xz)
python -m normal_parts.distant_prediction_results
python -m unittest tests.test_distant_prediction tests.test_grid_context tests.test_set_context tests.test_response_decoder
```
