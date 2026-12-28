# Separating a discolored patch from the rest of a component

After the [foreground texture check](SITE_DEBRIS.md), screw-bag photo 031 had a warning over most of a screw. The detector marked 4,815 pixels for a defect covering 929. On photo 020 it missed all 642 marked pixels in both runs. Some damaged surfaces had a color that also appeared in small healthy reflections.

## Three measurements

1. Reuse the [relative color abundance model](COLOR_ABUNDANCE.md) to compare color counts with the highest counts on healthy training photos. Require a peak above the healthy validation maximum at each of three smoothing scales. Strong color changes use the narrowest outline and weaker ones use the widest.
2. Keep an existing warning if it covers the narrow region, lies mostly within the wide region and has a similar area to the middle region. Protect very large warnings and small warnings with weak color evidence.
3. Train a convolutional network on every fourth healthy photo. In random crops, change two color differences inside soft ellipses while keeping the brightness and contrast inputs fixed. Ask the network to predict the changed area. Only use connected neural predictions supported by the middle color region and covering over 70% of the narrow region. Bound expansion by the next wider region.

The network alone responded to some healthy reflections. Requiring agreement with the color counts limits those responses. The scales, synthetic edits and combination rules were designed manually. Test failures informed these retrospective choices.

## Screw-bag replay

Pairs give random seeds 42 and 7. Pooled scores include healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 82 |
|---|---:|---:|---:|
| Previous | 69.56 / 67.22 | 56.51 / 56.85 | 13 / 13 |
| Narrow color region | 71.54 / 70.26 | 62.26 / 62.25 | 12 / 12 |
| Choose scale by peak strength | 73.32 / 71.91 | 63.99 / 63.98 | 12 / 12 |
| Also preserve agreement | 74.51 / 73.08 | 64.03 / 64.02 | 12 / 12 |
| Also use neural prediction | 74.74 / 73.37 | 64.00 / 63.88 | 12 / 12 |

Most of the gain came from multiscale color counts and preserving reliable earlier warnings. The network added 0.23 and 0.29 percentage points of pooled structural Dice but reduced the per-photo mean slightly. On 031 the revised outline contained 804 pixels, including 750 correctly marked pixels. That lost 105 true positives while removing 3,906 false positives. Both runs recovered 597 pixels on 020.

Logical anomaly masks were unchanged. Healthy alarm counts stayed at 13 and 14. The second run reduced the false alarm on healthy bag 081 from 1,366 to 566 pixels, slightly increasing pooled logical Dice. Combined Dice reached 93.72% and 93.69%.

## Verification

A separate fit reproduced network parameters, calibration thresholds and the narrow, scale-selected and final masks for all 341 bags in both runs. A further pass checked all four variants including the preservation control. Upstream masks were cached. With earlier counts for the other four products the five-product replay reached 81.22% and 80.74% structural Dice, with 99 and 102 complete misses of 432 damaged photos. Both runs still passed 12 of 15 product targets. A full rerun and blind evaluation remain necessary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --chroma-review
python -m unittest tests.test_site_chroma tests.test_color_abundance
```
