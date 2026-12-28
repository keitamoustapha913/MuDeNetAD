# Learning where a bend begins

The [strip classifier](SITE_SWEEP.md) found a tip that curves away from its normal position and then comes back. Its outline included the straight section before the bend. The previous rule followed the brightest point in every column and filled the gap to the expected position along the whole tip. On tray 067, 83 of the 243 highlighted pixels were outside the annotation.

## Training from healthy components

We select healthy examples with a visible extension. For each of 2,400 practice examples we choose a starting point, move the remaining columns away from the original axis and turn them back toward it. The known displacement and the median healthy profile give us a training mask. It starts where the simulated movement begins and includes both the original and displaced positions.

A small convolutional network reads a strip of 16 by 32 pixels. Each column supplies brightness and contrast relative to its own average. The network looks along the strip and predicts which pixels belong in the outline. It can leave the beginning of the strip unmarked. We project its probabilities back into the photograph before applying the 0.5 cutoff.

The live detector now uses this network by default. It leaves every earlier warning intact. The original component alignment, alarm, choice of strip and simulated target construction remain engineered. Only the stationary route activated this check in the five collections.

## Evaluation

We used 500 simulated smooth arcs on healthy validation views to test a different movement shape from the two straight segments used for training. Both simulations share the same definition of the affected area. The validation images also contributed to alarm calibration. These simulations test outlining independently of the alarm.

The broader comparison below includes every real proposal by the strip classifier. Both outline methods get the same views within each row. Proposals vary between starts, so compare methods within a row. The additional starts 17 and 23 vary this stage only.

| Start | Real proposals improved | Mean Dice before | Mean Dice learned | Simulated Dice before | Simulated Dice learned |
|---|---:|---:|---:|---:|---:|
| 42 | 15/22 | 57.08% | 63.91% | 77.48% | 88.42% |
| 7 | 15/25 | 51.95% | 59.66% | 77.48% | 87.71% |
| 17 | 10/20 | 56.59% | 59.69% | 77.48% | 88.19% |
| 23 | 13/21 | 56.48% | 61.97% | 77.48% | 87.55% |

These proposals include photos that already had a warning. Only tray 067 changed in the final predictions. Of its 170 marked pixels, the old outline covered 160. The new network reduced spillover into healthy material at the cost of leaving more damaged pixels outside the outline.

| Tray 067 | Correct pixels | Extra pixels | Missed pixels | Dice |
|---|---:|---:|---:|---:|
| Previous | 160 | 83 | 10 | 77.48% |
| 42 | 144 | 36 | 26 | 82.29% |
| 7 | 136 | 39 | 34 | 78.84% |
| 17 | 145 | 36 | 25 | 82.62% |
| 23 | 139 | 36 | 31 | 80.58% |

Pooled structural Dice on pushpins rose from 85.29% to 85.32% and from 85.52% to 85.54%. This small improvement on one photo provides limited evidence about real bends.

## Reproduction

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories.

```bash
python -m normal_parts.site_ribbon_check "${roots[@]}"
python -m normal_parts.site_ribbon_results "${roots[@]}"
python -m unittest tests.test_site_ribbon tests.test_site_sweep
```

The first command refits both stages of the strip detector, checks the earlier outlines against the saved counts and recounts the learned outlines. The second uses archived upstream counts, checks source annotation areas and recalculates the five-product scores. Inspection of benchmark failures informed development. A blind test is still needed.
