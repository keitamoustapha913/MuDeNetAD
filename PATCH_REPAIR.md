# Can the same appearance receive different warnings at different locations?

The [count repair study](COUNT_REPAIR.md) assigned one score to every patch of a given appearance type within each learned region. On pushpins even the best possible hard decisions under that restriction averaged only about 54% logical Dice. Here we retain a separate continuous description of each patch while keeping the learned count model for context.

## Learning what fits a position

The [position network](patch_repair.py) sees each healthy patch twice. Once it receives the mean and standard deviation of features at the correct site. The second time it receives those statistics from a different site in the product. It learns to distinguish those pairs using the observed color and texture, normal site statistics and standardized differences. The same procedure runs on each collection without supplied product coordinates. The site statistics are estimated from defect-free training photos.

The count network still sees 32 by 32 patches. We train the position network on grids with sides 32 and 64. Both grids use the same underlying 128 by 128 input. Each score is tested alone and added to the count logit. At side 64 we repeat each count score over four cells. A three-cell averaging window therefore covers a smaller area at the finer scale. Each map gets a separate maximum healthy validation cutoff and the same connected growth rule as the count experiment.

We also [standardize](patch_repair_scale.py) each smoothed signal using up to 64 evenly spaced normal training photos. Standard deviation is floored at its spatial median and at 0.00001. This variant interpolates the standardized count map before adding it at side 64. The different interpolation makes the finer comparison a joint change. None of these scores enters the hybrid inspector.

## Results across 1,568 photographs

Pairs give seeds 42 and 7. Healthy alarms are out of 575 photos. Logical overlap counts any correct pixel among 561 logical cases. All numbers below measure the standalone models.

| Method | Pooled logical Dice | Mean logical Dice per photo | Logical overlap | Healthy alarms |
|---|---:|---:|---:|---:|
| Count | 37.01 / 31.43 | 12.38 / 13.06 | 108 / 129 | 0 / 3 |
| Position 32 | 35.23 / 34.90 | 17.95 / 17.04 | 166 / 159 | 18 / 19 |
| Count plus position 32 | 38.85 / 35.54 | 17.37 / 17.55 | 161 / 163 | 9 / 14 |
| Position 64 | 29.75 / 29.46 | 15.08 / 15.11 | 146 / 152 | 8 / 13 |
| Count plus position 64 | 35.65 / 33.49 | 16.27 / 16.83 | 152 / 159 | 2 / 7 |
| Standardized sum 32 | 37.36 / 35.14 | 18.20 / 17.44 | 165 / 162 | 9 / 22 |
| Standardized sum 64 | 33.95 / 32.36 | 16.05 / 16.82 | 149 / 159 | 12 / 16 |

At side 32, the unscaled sum improved pooled logical Dice over each standalone signal in both fits. Relative to counts alone it reached 53 and 34 additional logical photos in aggregate, at a cost of 9 and 11 additional healthy alarms. Pooled structural Dice dropped from 16.34 / 16.04 to 7.59 / 5.40. Combined Dice changed from 34.90 / 29.35 to 34.85 / 30.93. Finer cells alone did not solve the localization problem.

| Product | Logical Dice, count | Position 32 | Count plus position 32 |
|---|---:|---:|---:|
| Juice bottles | 32.00 / 34.93 | 47.44 / 46.20 | 43.66 / 45.72 |
| Breakfast boxes | 62.55 / 60.77 | 57.94 / 57.75 | 59.69 / 58.45 |
| Screw bags | 0.00 / 0.11 | 0.00 / 0.00 | 0.08 / 1.02 |
| Pushpins | 0.50 / 5.84 | 23.80 / 23.60 | 10.71 / 14.71 |
| Splicing connectors | 62.37 / 41.95 | 37.64 / 39.08 | 60.30 / 46.13 |

A fixed sum weakened the best signal for juice bottles, breakfast boxes and pushpins in both fits. The pushpin gain over counts still falls short of the earlier learned-group masked excess baseline of 45.50 / 48.58%. Bags remain the clearest failure. A typical position gives little information about a freely moving component. A suitable next comparison would learn how reliable position is for each region using held-out healthy examples.

## Calibration cross-check

The raw and standardized runs independently reproduced the same count control in all ten fits. Relative to the older batched calibration, the new single-image calibration predicted one fewer false pixel on breakfast box 035 at seed 7. The [cross-check](patch_repair_calibration.py) confirms identical smoothed count maps on all 83 logical test photos. Switching the lower cutoff from −1.9821813107 to −1.9821810484 reduces the mask from 155,409 to 155,408 pixels under either peak threshold. The [report](patch_repair_report.py) checks this difference against the saved diagnostic, verifies correct pixel totals and checks agreement of both fresh controls.

## Reproduction

Run in the vision environment. Each file contains a record per seed, with validation cutoffs and group totals. Report columns after the method give logical, structural and combined results. Each list contains pooled Dice, mean Dice, number of defects with overlap and healthy alarms.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for root in "${roots[@]}"
do
    name=${root##*/}
    python -B -m patch_repair_check "$root" | cmp - "patch_repair_$name.txt" || exit 1
    python -B -m patch_repair_scale "$root" | cmp - "scaled_repair_$name.txt" || exit 1
done
python -B -m patch_repair_calibration "${roots[1]}" 7 | cmp - patch_calibration.txt
python -B -m patch_repair_report
python -B -m unittest tests.test_patch_repair tests.test_count_repair
```
