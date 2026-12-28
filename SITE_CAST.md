# Finding a second patch with the same color change

The [reflection check](SITE_GLINT.md) found a long bright line on breakfast box 022. Its outline missed 3,497 annotated pixels, including a separate patch of 2,633 pixels below the fruit. Widening the band also picked up unaffected tray material. We tested whether the two patches shared a color change relative to what healthy trays look like.

## Learning the ordinary color

For bright pixels in the previously discovered region, predict green minus blue and red minus green from position and mean brightness. Fit a linear regression and a neural network on every sixteenth eligible pixel of each healthy training photo. Choose the predictor with lower mean squared error on the 62 healthy validation photos. A preliminary neural version trained with absolute error also marked part of the rim. We switched to squared error after reviewing this failure.

The initial warning supplies a reference at inference time. Take the median difference between observed and predicted colors inside it. Require a shift larger than the median healthy pixel error. Also require that no comparable healthy validation photo shows a shift at least as strong in that direction at the same location. Compare photos with at least half the expected sample coverage. With no comparable examples, keep the initial warning.

Add pixels whose errors are closer to the observed shift than to zero, provided a majority in the local neighborhood agree. The neighborhood width comes from the earlier estimate of object scale. This preserves the initial warning and allows separate patches. The model never fits parameters on a test image.

## Results on real defects

Only one photo qualified in the replay. The check requires a new reflection warning on a previously empty prediction. All other counts were carried forward.

| Prediction on 022 | Dice (%) in seed 42 | Dice (%) in seed 7 |
|---|---:|---:|
| Original reflection band | 74.46 | 74.46 |
| Linear color prediction | 90.67 | 90.67 |
| Neural color prediction | 90.19 | 89.43 |
| Selected using healthy validation error | 90.67 | 89.43 |

Validation error favored linear regression in seed 42 (65.12 versus 66.27) and the neural model in seed 7 (61.41 versus 65.12). The selected outlines covered 7,532 and 7,457 of 8,878 annotated pixels, up from 5,381. Mean structural Dice on the 90 damaged boxes reached 53.01% and 50.65%. Complete misses stayed at 20 and 25. No healthy or logical predictions changed. This experiment provides no evidence of a neural advantage over linear regression.

## Testing completion separately

On each of 102 healthy test boxes we changed the same two channels by opposite amounts in two separated patches, preserving brightness. We gave the model the exact first patch. We also supplied the same warning on the unchanged photo to measure unwanted expansion. These tests deliberately bypass the reflection detector.

| Outcome | Seed 42 | Seed 7 |
|---|---:|---:|
| Mean Dice from first patch alone | 66.10% | 66.10% |
| Mean Dice after completion | 91.41% | 91.12% |
| Photos with improved Dice | 95 | 94 |
| Second patch found at least partially | 99 | 99 |
| Unchanged photos with expanded warning | 6 | 6 |

Without the location check, both runs reached all 102 second patches but expanded 18 false warnings. The largest remaining false expansions added 10,267 and 9,560 pixels. The synthetic changes are deliberately consistent, and an exact first patch makes this task easier than real localization. The same examples informed the location check. These are retrospective diagnostics, not independent validation.

## Reproduction

Compare `glint_learned`, `cast_linear`, `cast_neural` and `cast_selected`.

```sh
python -m unittest tests.test_site_cast
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --cast
```

With the fitted breakfast box `cast_check` and dataset path `root`, run the separate simulation in sorted order.

```python
from normal_parts.data import read
from normal_parts.site_cast_probe import probe

rows = probe(cast_check, (read(p) for p in sorted(root.glob("test/good/*.png"))))
print(rows.mean(0), (rows[:, 1] > rows[:, 0]).sum(), rows[:, -1].max())
```
