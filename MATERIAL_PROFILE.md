# Learning how far a colour change extends

Among the three collections below the structural target, juice bottles had the largest sum of false-positive and missed pixels on damaged images. The [previous detector](MOBILE_COPY.md) marked 49,157 pixels on bottle 051 for a 5,486-pixel defect. It had the opposite problem on 055, where it found less than a quarter of the affected area. Classifying each row as one of the known variants made it hard to recognize a partial mixture.

## Learning from normal colours

The [patch tracker](TRACK_RESIDUAL.md) identifies moving labels and the appearance group of the symbol. Only bottles qualified for that earlier stage. We register 335 good training images, exclude the moving patches and learn the mean colour and variation at each visible location for each discovered group. We require at least eight observations per group at that location.

We train a small neural network with normal pixels and artificial colour changes. For each synthetic example we move a normal colour 15% to 100% of the way along the difference between two groups' average colours at the same location. The network receives the observed colour, expected colour, normal variation and standardized difference. It learns to distinguish a changed pixel from an ordinary one. No real defect masks enter training.

During inspection, the expected group comes from the symbol. At each confidence threshold the detector sums the fraction of unusual pixels in each visible cross section minus one half. It chooses the interval from the learned material boundary with the highest cumulative evidence. Hidden rows contribute nothing. A separate statistical control uses the mean absolute standardized difference.

## Keeping other warnings intact

Using the neural interval whenever available hurt logical Dice. On logical bottle 033 at seed 42 it would shrink a useful 43,304-pixel warning to 10,666 pixels. The selected rules compare areas of the previous prediction, neural estimates and statistical evidence before accepting a shorter interval. They require strong evidence to extend an existing warning. If the symbol is a poor match and a local patch warning is much smaller, the inspector can use that local warning. It can also fill an empty prediction with high-confidence pixels.

The 54 good validation images set the maximum unusual pixel counts. For a warning larger than the learned material region itself, we require normal counts at every threshold, a normal symbol match and no patch warning before clearing it. This removed one 78,124-pixel false alarm at seed 7. The interval assumption, thresholds and decision rules are hand-designed. The experiment used feedback from benchmark failures.

## What changed on bottles?

Pairs show training seeds 42 and 7 on the same photographs. Each control starts from the previous predictions.

| Method | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Previous | 89.65% / 88.60% | 67.29% / 60.48% | 86.65% / 85.64% |
| Statistical interval alone | 87.08% / 86.03% | 68.69% / 63.20% | 84.72% / 83.83% |
| Neural interval alone | 87.23% / 87.84% | 72.49% / 67.76% | 85.16% / 85.83% |
| All corrections except clearing oversized alarms | 89.90% / 88.87% | 76.74% / 71.53% | 88.18% / 87.41% |
| All corrections | **89.90% / 89.94%** | **76.74% / 77.36%** | **88.18% / 88.32%** |

On bottle 051, predicted area fell to 7,341 and 7,579 pixels. On 055, the inspector found 34,826 and 34,840 of 36,897 marked pixels. Complete physical misses fell from 18 and 17 to 14 and 12 of 94. Complete logical misses fell from five and six to four and three of 142. Neither run flagged a good bottle.

Mean structural Dice per damaged bottle rose to 58.03% and 57.84%. Even a weak overlap counts as finding a defect. On 014 the new predictions covered only 105 and 66 of 1,870 marked pixels. The 85% structural target remains open.

## Verification

Run the following from the repository root in the vision environment. The first command replays the saved counts. The remaining commands refit the eligible models and regenerate the archive.

```bash
python -m normal_parts.material_profile_results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
folder=$(mktemp -d)
python -m normal_parts.material_profile_check ~/Downloads/juice_bottle "$folder"
python -m normal_parts.material_profile_results "$folder"
```

Independent fits produced identical compressed validation and test count reports at both seeds. The replay archive also records the 60,802-pixel area of the material region learned from the normal images. Earlier predictions and patch alternatives use saved counts. The output lists pooled logical, structural and combined Dice, mean structural Dice, physical misses, good alarms, mean logical Dice and logical misses. Reproducibility on this development set does not establish blind generalization.
