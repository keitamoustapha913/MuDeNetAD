# Did the boundary move, or did the materials mix?

On damaged breakfast box 081, the [previous detector](SITE_RELATIVE_PATCH.md) highlighted 37,568 pixels in the first run. Of those, 37,389 were correct, but the annotation covered 105,590 pixels. The two materials were scattered across both regions. A similar amount of unexpected material along one edge can simply mean the boundary moved. Averaging the evidence across a region loses this distinction.

## Two learning tasks

1. **Recognize the material.** The system erodes each discovered mask by four grid cells to obtain training labels away from its boundary. It learns to predict the region of origin from color and texture at three scales on healthy training photos. It excludes the region containing the mobile inventory from pair comparisons. Each remaining region must have at least eight interior sites.
2. **Recognize the pattern.** For each ordered pair, sort sites in the first region by distance to the second. Split them into eight equally populated bands. In each band average the neural probability of seeing material from the second region. A second network learns from simulated profiles. An edge shift or an isolated patch keeps the incoming prediction. A scattered mixture marks both regions. A wholesale substitution marks the receiving region. To act, the predicted class must also score above its highest healthy validation value for the pair.

The simulations use 128 positions. Mixture probability can increase with distance. Early simulations without localized negative examples incorrectly widened the warning on structural photo 029. Uniform mixture simulations with those negatives still missed 081 in one run. We investigated these cases during development, so the results are retrospective. The synthetic pattern classes, band count and mask combination rules are hand-designed. Replacing an incoming warning can discard unrelated damage.

## Breakfast box results

Pairs show seeds 42 and 7. All values are Dice percentages. The mean control trains and tests the same classifier after replacing every band with the profile average.

| Method | Logical | Structural | Combined | Mean structural per damaged photo |
|---|---:|---:|---:|---:|
| Previous | 86.126 / 82.427 | 74.953 / 66.997 | 83.343 / 79.692 | 36.717 / 34.995 |
| Mean control | 82.038 / 78.774 | 78.034 / 72.886 | 81.059 / 78.387 | 37.442 / 36.756 |
| Scattered mixtures only | 86.126 / 82.427 | 77.368 / 69.920 | 83.910 / 80.380 | 37.193 / 35.517 |
| Full spatial profile | 86.134 / 82.536 | 78.034 / 72.886 | 84.075 / 81.188 | 37.442 / 36.756 |

Distance information protected logical localization. The mean control made overly broad predictions on shifted boundaries. Both methods achieved the same pooled structural result. The full profile improved all 12 changed photos in each run. Correct overlap on 081 reached 98,929 and 97,345 pixels. Excluding that photo, structural Dice still increased from 76.085% to 76.806% and from 67.549% to 71.426%. Removing any one defective photo left combined Dice at or above 83.809% and 80.849%.

The improvement concerns outline quality. Structural misses remained 39 and 38 of 90. Logical misses remained 3 and 5 of 83. Healthy alarms remained 0 and 2 of 102. Both runs still fall short of the 85% structural target.

## Five-product replay

Only breakfast boxes qualified for this comparison. The other four products retained their incoming counts. These results do not establish transfer to unseen products.

| Metric across five products | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 87.050% | 87.684% |
| Pooled structural Dice | 79.041% | 75.790% |
| Pooled combined Dice | 86.223% | 86.768% |
| Mean combined Dice per defective photo | 69.755% | 70.213% |
| Logical misses of 561 | 11 | 11 |
| Structural misses of 432 | 94 | 86 |
| Healthy alarms of 575 | 15 | 21 |

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --material-spread
python -m unittest discover -s tests -p test_site_material_spread.py
```

The verification reused upstream region discovery and incoming predictions. Reloading the original photos, rebuilding the features and refitting both networks reproduced all comparison counts. Every stage passed class, annotation area and overlap bounds checks across all 1,568 photos per seed.
