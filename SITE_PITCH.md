# Learning when a repeating surface is damaged

The [previous detector](SITE_SHORTFALL.md) measured the expected lengths in three damaged bags and returned empty masks. On 021 part of one side of the shaft is missing. On 022 and 034 the repeating surface is disrupted. An early classifier also reacted to reflections and nearby parts when the crop was tilted.

## What changed

1. Use the neural length and position estimates to extract views of two apparently normal-length parts. Fit a straight line to the brightness centers in each view, repeatedly ignoring points far from the fitted line. Resample along this line. Skip scoring if the area being scored would extend outside the original crop.
2. On every third healthy training photo, collect the aligned views. The two fits supplied 223 and 214 views. Measure the strongest recurring spatial frequency in the median spectrum of local brightness differences. Both fits found about five pixels between repetitions in the aligned view.
3. Train a convolutional network on synthetic local deformations, color changes and regions replaced by background sampled from the same view. Supply brightness, color differences, local detail and the difference in detail one learned period apart. The control uses the same architecture and random seed with the last input channel set to zero.
4. Calibrate each network separately on supported views from healthy validation photos, 97 and 96 views respectively. Require a stronger peak than any of those views. The learned-period thresholds were 0.9442 and 0.8135. Only examine photos with an empty earlier prediction.
5. Keep the connected region surrounding the peak above 0.4 and project it onto the original photo. For peaks near the side of the sampled band, also test a margin of half the measured spacing, rounded to the nearest pixel.

The network learns from healthy views and synthetic alterations. The alignment method, two-length requirement, sampling windows, corruption types, score cutoff for outlining and margin rule are engineered. Test errors informed development.

## Screw-bag replay

Each pair shows seeds 42 and 7. Pooled scores include healthy alarms.

| Method | Structural Dice (%) | Mean per damaged bag (%) | Misses out of 82 | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 81.32 / 81.86 | 72.10 / 72.71 | 7 / 6 | 4 / 2 |
| Without the spacing channel, with margin | 81.80 / 82.24 | 74.01 / 75.48 | 5 / 3 | 4 / 3 |
| With spacing, core only | 81.91 / 82.47 | 74.75 / 75.41 | 4 / 3 | 4 / 2 |
| With spacing and margin | **81.92 / 82.47** | 74.82 / 75.47 | 4 / 3 | 4 / 2 |

The control missed 021 in seed 42 and flagged healthy bag 093 in seed 7. The final version changed only the three damaged photos in both seeds. Dice rose from zero to 65.35% and 62.54% on 021, 80.28% and 84.44% on 022, and 77.25% and 78.87% on 034. Only 021 benefited from the margin. The control scored slightly higher on mean structural Dice in seed 7. Three recoveries are limited evidence for generalization.

## Verification

Repeating both network fits reproduced their weights and healthy calibration thresholds. All three masks matched pixel for pixel on each of 341 bags in both runs. The comparison used cached earlier predictions and fitted upstream models. Counts for the other four products were carried forward. The ongoing clean run through the shortfall stage predates this experiment. Blind evaluation remains necessary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --pitch
python -m unittest tests.test_site_pitch
```

Compare `short_obstruction`, `pitch_control`, `pitch_core` and `pitch_margin`.
