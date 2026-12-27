# Can a learned alarm replace the surface cutoff?

The [separate-band detector](ANNULUS.md) uses a margin chosen after reviewing benchmark failures. We tested replacing that decision with a classifier that sees only good photos and simulated changes during fitting. This experiment is a comparison with the last surface step removed. The main detector retains the previous decision.

## Which regions are available?

For each product, refit the two normal patch networks in each run on every fourth training image. Keep the five connected positive regions with the largest sums in the selected surface group. Project each to image resolution with the existing four-pixel expansion. Check the leading sum against the archived validation and test values and verify the leading mask's area and intersection wherever counts were previously saved.

The following diagnostic compares these fixed proposals with annotations on structural photos missed by the current detector. It assumes an ideal selector that can choose the best single mask. It even includes photos already carrying an incorrect prediction, which the proposed alarm cannot change.

| Breakfast-box misses | Run A | Run B |
|---|---:|---:|
| Total | 28 | 29 |
| Leading region touches damage | 7 | 6 |
| Any of five touches damage | 17 | 16 |
| Best of five has at least 25% Dice | 7 | 9 |
| Best of five has at least 50% Dice | 1 | 2 |

Across bottles, bags, pushpins and connectors the five proposals touched **none of the other 21 misses in either run**. Even a perfect selector limited to these outlines would leave at least 32 and 34 of the 49 and 50 complete misses. This bound applies only to the selected surface and these five proposals. It leaves out every other possible source of regions.

## Training the alarm

Use the next training photo in each group of four as an independent background. Make one synthetic example per background, cycling among a surface disruption, a shaded ellipse and a thin strand. The location comes from the same learned surface group. Each candidate is described by ten measurements of response strength, spread, shape and nearby negative responses. Normalize each feature by its 95th percentile on unmodified training backgrounds from the same product and apply a log transform.

Use candidates from unmodified photos as negatives and those reaching at least 25% Dice against a simulated change as positives. Compare a neural network with 16 hidden units against a linear classifier. Each uses 500 balanced batches. In the transfer comparison, exclude the target product from classifier fitting. The patch model, feature normalization and calibration still use good target photos. This is a partial transfer test.

Only previously empty predictions can receive an alarm. Select the candidate with the highest learned score if it exceeds the maximum score on good validation photos. Compare using all products for that maximum with using only the target product.

## Results

Each pair shows A and B. Synthetic counts require a selected region with at least 25% overlap Dice. Of 445 simulated changes, only 206 and 218 had a qualifying candidate. The all-product fits reuse synthetic examples during evaluation, so synthetic comparisons below use held-out classifier fits only.

| Classifier | Calibration | Synthetic recoveries | Physical misses across five products | Good photos flagged out of 575 |
|---|---|---:|---:|---:|
| Neural | Shared | 64 / 97 | 50 / 51 | 2 / 2 |
| Linear | Shared | 60 / 91 | 50 / 51 | 2 / 2 |
| Neural | Per product | 133 / 140 | 50 / 51 | 35 / 48 |
| Linear | Per product | 133 / 144 | 50 / 51 | 17 / 38 |
| Existing surface decision | Per product with engineered margin | — | **49 / 50** | **2 / 2** |

The shared maximum rejected every proposed change to real predictions. Calibrating separately recovered many simulated changes but produced more false alarms. Fitting the neural classifier on all products and calibrating separately recovered the previous box 008 only in B, with 34 and 48 total good-photo alarms. No variant recovered an additional real defect beyond the current detector. This benchmark informed the investigation.

The next useful experiment should improve which regions are proposed and their shapes. Lowering the alarm threshold alone cannot fix missing or poorly outlined regions.

## Reproduce

Run from the repository root in the vision environment. The first two commands use the saved counts. The remaining commands regenerate them.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.sieve_results
python -m unittest tests.test_sieve
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
folder=$(mktemp -d)
python -m normal_parts.sieve_check "$folder" "${roots[@]}"
python -m normal_parts.sieve_results "$folder"
```
