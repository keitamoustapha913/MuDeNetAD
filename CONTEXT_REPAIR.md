# Which region explains a mismatch?

The [distant prediction study](DISTANT_PREDICTION.md) found that a model trained to recognize exchanged measurements could rank anomalous images relatively well but often pointed at the wrong region. For example, an unexpected label can make the liquid look wrong too. We tested whether replacing each suspect cell with its expected measurements makes the *rest* of the photograph easier to predict.

## Measuring a repair

The earlier predictor fits a linear map from normal observations to the expected measurements in each hidden block. It cannot see the block or its immediate neighbors. We express both fitted halves as a single averaged matrix. That lets us calculate the effect of replacing each of the 256 cells without rerunning the whole predictor 256 times.

For a standardized observation vector `x` and prediction matrix `W`, the residual is `r = x - xW`. Let `d` contain the six residuals from the chosen cell and zeros elsewhere. Replacing the cell's measurements with their predicted values gives a new residual `r - d + dW`. The chosen cell cannot predict itself. The drop in squared error outside the cell is therefore `-2 r·(dW) - ||dW||²`. A positive value means that correcting this cell also helps elsewhere. We verified the calculation against explicit replacements in a [unit test](tests/test_context_repair.py).

The [implementation](normal_parts/context_repair.py) retains six contributions whose sum gives that drop. We compare three ways of using the information.

- **Outside** scores the drop outside the cell alone.
- **Global** adds the removed cell's own squared error. The **cell** control uses only that squared error. Both average channels before clipping negative scores to zero and calibrating.
- **Channel repair** adds the contributions to the corresponding within-cell errors and clips each channel separately before calibration. Its **direct** control is the earlier linear predictor with the same per-channel calibration.

## Learning the shape of an inconsistency

We also trained a small convolutional network to find rectangular exchanges between normal photographs. Each exchange copies all six measurements from the same location in another normal image. Height and width vary independently from two to eight grid cells. The mask covers the rectangle even if some copied features happen to match. The model sees clean examples and four edited copies per training query.

For each target product we train the network on the other four. Each source reserves the last third of its normal training images as queries and fits its reference on the rest. The target still supplies its own normal training set for the linear predictor and validation set for calibration. No real anomaly labels enter training.

**Plain** uses the magnitudes of the standardized observations and prediction errors. **With repair** also sees six signed contributions to the distant error change. The two conditions use the same initialization, batches and architecture. The plain network has zeros in the six extra channels.

## Results on real logical defects

Image AUROC averages equally across the five products. Dice is the mean over 561 logical images. Proposal masks keep pixels above half the image's maximum grid score. Calibrated masks keep pixels above the highest normal validation peak for that product. For the linear scores, calibration also scales each feature using validation scores, excluding each validation photograph from its own scale. The neural networks use their output scores directly. Clean alarms count images out of 575.

| Method | Image AUROC | Proposal Dice | Calibrated Dice | Clean alarms |
|---|---:|---:|---:|---:|
| Direct | 70.12 | 14.03 | 5.03 | 7 |
| Channel repair | 72.02 | 13.36 | 5.73 | 4 |
| Cell | 69.04 | 13.30 | 4.65 | 14 |
| Global | 71.01 | 12.16 | 4.80 | 5 |
| Outside | 70.96 | 7.43 | 2.47 | 4 |
| Plain, seed 42 | 69.38 | 26.65 | 9.93 | 16 |
| With repair, seed 42 | 71.19 | 25.22 | 5.42 | 17 |
| Plain, seed 7 | 70.58 | 29.30 | 6.57 | 5 |
| With repair, seed 7 | 72.25 | 25.23 | 8.22 | 15 |

The repair signal improved neural image ranking at both seeds. It also moved the strongest response inside the annotation on five more images at each seed, from 214 to 219 and 200 to 205. But adding it reduced proposal Dice on 281 and 291 images while improving 238 and 239. The simpler plain model produced the stronger proposals. Compared with direct linear prediction, it improved 389 and 396 images and worsened 138 and 154.

### Is this just a larger mask?

We shifted every proposal by half the image height and width with wraparound. That preserves its area exactly. The plain network's proposal Dice dropped from 26.65% to 6.99% at seed 42 and from 29.30% to 11.43% at seed 7. Direct prediction fell from 14.03% to 0.64%. The network retains more overlap after a shift, so coverage matters, but the original locations contribute substantially. A single shift does not estimate all chance overlap.

### How many useful predictions are rejected?

We kept the plain network's half-height proposal only if its calibrated mask was nonempty. The table shows both seeds as 42 / 7. Rejected logical images contribute zero Dice.

| Product | Logical images | Accepted | Proposal Dice before rejection | Dice after rejection |
|---|---:|---:|---:|---:|
| Juice bottle | 142 | 93 / 89 | 33.91 / 30.15 | 29.64 / 26.75 |
| Breakfast box | 83 | 37 / 23 | 33.06 / 32.32 | 18.10 / 10.96 |
| Screw bag | 137 | 16 / 4 | 15.04 / 28.00 | 0.85 / 1.22 |
| Pushpins | 91 | 3 / 9 | 19.32 / 18.27 | 0.36 / 1.02 |
| Splicing connectors | 108 | 21 / 22 | 33.06 / 36.79 | 7.39 / 9.45 |
| All | 561 | 170 / 147 | 26.65 / 29.30 | 11.87 / 10.68 |

This separates two losses. Rejection cuts mean Dice to 11.87% / 10.68%. Applying the validation cutoff to each pixel further reduces it to 9.93% / 6.57%. On 575 simulated exchanges in clean test photographs the plain network's proposal Dice was 33.17% / 31.80%. Synthetic exchanges may involve nearly identical measurements, and a rectangular edit rarely matches the exact shape of a real logical violation.

The study is retrospective. The fixed grid does not discover component boundaries. The full detector remains unchanged. A useful next test is whether the shape and extent of a group of unusual cells distinguish coherent violations from isolated normal peaks, especially for moving inventories.

## Reproduction

The [collector](normal_parts/context_repair_check.py) fits both seeds. The [audit](normal_parts/context_repair_results.py) checks the direct predictor's peaks against the earlier study, verifies the area of each shifted mask and recomputes the tables from the [records](normal_parts_context_repair_results.json.xz). A repeat fit with the added shift control reproduced all earlier scores and counts exactly.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.context_repair_check "${roots[@]}" | cmp - <(xz -dc normal_parts_context_repair_results.json.xz)
python -m normal_parts.context_repair_results
python -m unittest tests.test_context_repair tests.test_distant_prediction tests.test_grid_context tests.test_set_context
```
