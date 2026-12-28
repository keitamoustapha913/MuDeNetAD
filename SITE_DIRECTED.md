# Finding absent material on repeated parts

The [previous standalone model](SITE_RIM_GAP.md) missed 48 of 81 physically damaged pushpin photos in each run. A broken part can leave ordinary-looking background where a piece should have been. Color checks alone have little reason to highlight that space.

## Recover the expected shape

The existing stationary occupancy model learned 15 recurring locations and a color response from healthy photos. We connected that model to the repository's directed template and completion routines. The shared pipeline attempts this check when it discovers stationary sites. It uses no collection name or supplied coordinates.

The template aligns repeated colored bodies by their principal direction and takes the median appearance. A consistent narrow extension beyond the body supplies training targets for a neural network. It predicts the direction of that extension using the body profile, location, orientation and dimensions. The extension itself is excluded from the input. The model learned from 372 healthy photos. Another 69 healthy photos supplied limits for component length, visibility of the extension, end shape and bending.

The check leaves substantial earlier warnings alone. On remaining photos with the expected number of candidates, it looks for an unusually short body, weak extension, incomplete end or unusually curved extension, in that order. It estimates the missing area from the intact template and the surviving fragment. The alignment, thresholds, order of checks and geometric projection are engineered. This experiment reuses prior research code and does not establish fully neural discovery.

## Pushpin replay

Pairs give seeds 42 and 7. Pooled scores include healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 81 |
|---|---:|---:|---:|
| Previous | 43.56 / 43.63 | 26.62 / 28.16 | 48 / 48 |
| Reconstruct short bodies | 52.16 / 52.33 | 40.46 / 42.00 | 32 / 32 |
| Also extend in a straight line | 56.56 / 56.78 | 60.60 / 62.14 | 7 / 7 |
| Predict direction with a neural network | 57.15 / 57.29 | 61.65 / 62.97 | 7 / 7 |
| Realign surviving fragments | 58.70 / 58.86 | 63.13 / 64.46 | 7 / 7 |
| Check each end | 59.25 / 59.42 | 65.65 / 66.98 | 4 / 4 |
| Check curvature | 59.48 / 59.66 | 66.66 / 67.99 | 3 / 3 |

The learned direction improved pooled Dice by 0.59 and 0.51 percentage points over straight extension. Most of the gain came from identifying missing material. On example 015, realignment increased overlap from 52 to 350 of 473 marked pixels in the first run.

No logical or healthy predictions changed. Logical Dice stayed at 91.97% and 91.98%, and one healthy alarm remained per run. Combined Dice reached 91.42% and 91.44%. The remaining complete misses were foreign objects in examples 050, 054 and 058. Broad warnings around extra objects still cost many false-positive pixels.

## Five-product scope

We checked all incoming pushpin masks against archived pixel counts. Refitting the directed template and network from the same healthy occupancy models reproduced all six outputs pixel for pixel on every one of the 310 test photos for both seeds (3,720 mask comparisons).


With earlier counts for the other four products, pooled structural Dice reached 79.48% and 79.02%. Mean structural Dice per damaged photo reached 49.48% and 49.54%. Complete physical misses fell from 160 and 163 to 115 and 118 of 432. These results are retrospective. Independent blind evaluation is still needed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --directed
python -m unittest tests.test_site_directed tests.test_axis_completion
```
