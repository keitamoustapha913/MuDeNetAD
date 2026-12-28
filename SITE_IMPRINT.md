# Distinguishing rotated labels, missing strokes and torn paper

After the [narrow obstruction check](SITE_SLIVER.md), some rotated labels only triggered an alarm over the changed fruit picture. On photo 085 the predicted 4,440 pixels all overlapped the annotation, but the complete defect covered 11,611 pixels. Six examples of missing print still had empty predictions.

## How the check works

1. **Estimate orientation.** Compare the discovered moving part with every healthy appearance group at four orientations. The lowest healthy upright match and the largest advantage of an alternative orientation on validation images set the acceptance limits. Only use a quarter turn when the new outline overlaps the earlier warning. A half turn keeps the same frame axes and leaves the earlier prediction intact.
2. **Estimate the frame.** Align enlarged healthy patches and average them. Strong changes near opposite edges give the footprint of the recurring frame. Transform that footprint to the position and orientation of the best match. On 085 this recovered 10,908 annotated pixels with a prediction of 11,009 pixels.
3. **Learn missing strokes.** For photos without a warning, reuse the [print locator](SITE_GLYPH.md). Erase parts of recurring dark strokes in healthy training patches and train a small neural classifier. Use the maximum response on healthy training and validation examples as the limit. The earlier experiment used validation patches for simulated examples as well. This one restricts simulation to training photos.
4. **Separate missing ink from torn material.** Estimate normal appearance around the printing for each variant. Keep differences connected to the neural prediction. If the region is brighter than usual, a direct comparison with the expected ink can give a tighter outline. If it is darker, expand through nearby discrepancies to include damaged paper beyond the strokes.

The orientation choices, edge search, brightness rule and thresholds are engineered. Test errors informed these decisions. The network supplies the missing-stroke evidence. The orientation comparison is a template search.

## Bottle replay

Pairs give seeds 42 and 7. Pooled scores include healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 94 |
|---|---:|---:|---:|
| Previous | 78.92 / 79.36 | 62.09 / 62.35 | 15 / 15 |
| Quarter-turn outlines | 82.49 / 82.60 | 63.96 / 63.98 | 15 / 15 |
| Also detect missing strokes | 82.63 / 82.74 | 69.42 / 69.53 | 4 / 4 |
| Also refine connected damage | 83.01 / 83.12 | 73.50 / 73.52 | 4 / 4 |

The orientation check improved coverage on five already detected labels. The neural check recovered eleven previously missed defects in both runs. A recovered defect means at least one pixel overlaps the annotation. It does not imply a complete outline. Healthy and logical masks stayed unchanged. Combined bottle Dice reached 83.37% and 83.42%.

Across the five products pooled structural Dice reached 84.94% and 84.55%. Both runs passed 13 of 15 pooled targets. The structural target is above 85% for each product.

## Verification

A separate fit from the same healthy images and discovered parts reproduced the confidence limits and neural weights. All three variants matched on all 330 bottles at each seed. The remaining completely missed physical photos were 009, 018, 070 and 072 in both runs. Earlier predictions and counts for the other products were cached. Full retraining of the entire pipeline and blind evaluation remain outstanding.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --imprint
python -m unittest tests.test_site_imprint tests.test_site_glyph
```
