# Does an unusual color cover an entire object?

The [trace experiment](SHARED_TRACE.md) found part of the damage in all 81 damaged pushpin photographs. Looking at the largest outline errors revealed two opposite problems. On 045 and 062 the detector highlighted a green body but missed its metal tip. On 035 it included too much of the area around a red stain.

## Learn shape separately from color

The [optional review](normal_parts/shared_recolor.py) builds a palette from healthy compartment interiors and a typical body and tip from aligned healthy items. Healthy validation photos set the limit for unusual colors. The review rotates the learned shape and searches for a pose supported by both the unusual body color and a visible extension.

When the unusual region closely matches the body, we include bright extension pixels near the predicted tip and expand them by one pixel. A weak shape match with a concentrated color peak suggests a stain. In that case we keep unusual pixels within two pixels of the strong color region. We retain the previous prediction when its area and the unusual region differ too much. These gates, color cues and contour widths are engineering choices informed by test failures. We compared several widths and area limits on this benchmark.

Only the pushpin training set qualified for the repeated array comparison when we reran discovery on the five healthy training collections. The model receives no product name or test annotation. The previous four collections' counts are reused. The default inspector stays unchanged.

## Measurements

Pairs show seeds 42 and 7. Both runs changed the same seven damaged photos. Healthy and logical predictions retained their previous counts.

| Outline choice | Pooled structural Dice | Mean per damaged photo |
|---|---:|---:|
| Previous neural trace | 84.03 / 84.15% | 78.95 / 79.87% |
| Transfer whole template | 84.44 / 84.46% | 79.61 / 80.32% |
| Add expected tip to unusual color | 84.70 / 84.72% | 79.73 / 80.44% |
| Add visible tip only | 84.74 / 84.76% | 79.76 / 80.47% |
| Combine visible and expected tip | 84.83 / 84.85% | 79.78 / 80.49% |
| Expand visible tip by one pixel | **85.051 / 85.068%** | **79.87 / 80.58%** |

The 81 damaged photos contain 32,867 annotated pixels. The selected masks cover 32,950 / 33,515 pixels with 27,989 / 28,235 correct. For 035 the first run went from 111 correct out of 396 predicted to 123 out of 130. For 045 the overlap increased from 660 to 834 out of 936 annotated pixels. There are regressions too. On 061, the first run lost ten correct pixels at the same predicted area.

## How stable is the pass?

Only 40 / 54 extra false positive pixels would erase the margin above 85%. Reverting the change to 035 alone drops both runs below target. Across 10,000 paired bootstrap resamples of the 81 damaged photos, the central 95% of structural Dice scores spans 82.21–87.50% / 82.35–87.50%. Only 51.35% / 51.88% of resamples clear 85%. The corresponding intervals for the gain over the neural trace are +0.19 to +2.10 / +0.24 to +1.69 percentage points.

This measures sensitivity to the mix of familiar cases. It cannot account for choosing rules after inspecting test errors or establish performance on unseen products. The pooled benchmark now passes 12 of 15 targets. Mean structural Dice across all 432 damaged photographs is still only 53.92 / 53.38%.

## Reproduction

Run in the vision environment. The color and shape proposal stage is deterministic and shared by both seeds. The report replays stored counts and resamples paired photographs with replacement. Fresh fits matched all 310 records at both seeds. The live check retrains from healthy images and compares annotated area, predicted area and overlap on every test photograph. It does not check pixel-for-pixel identity.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m normal_parts.shared_recolor_check .artifacts/five/pushpins | gzip -9n | base64 > shared_recolor.txt
python -B -m normal_parts.shared_recolor_report
for seed in 42 7; do
  python -B -m normal_parts.shared_recolor_live .artifacts/five/pushpins "$seed"
done
```

## Which limitation matters next?

Run `python -B -m normal_parts.shared_error_budget` to separate structural errors by cause. Counts here cover damaged photographs only.

| Product | Defective pixels on completely missed photos | Other missed pixels | Excess predicted pixels |
|---|---:|---:|---:|
| Breakfast box | 110,808 / 89,099 | 175,326 / 176,425 | 349,562 / 419,736 |
| Screw bag | 40,501 / 40,055 | 32,310 / 37,128 | 31,850 / 24,329 |
| Splicing connectors | 23,158 / 34,582 | 31,726 / 27,468 | 54,724 / 50,551 |

Breakfast boxes account for the largest number of excess pixels. A recurring 81,984-pixel prediction alone adds 63,164 / 196,938 excess pixels on damaged boxes. Seven logical examples in each run also receive predictions of that size. Equal areas do not prove equal outlines. Inspect the underlying region proposals before shrinking them, as a whole compartment can genuinely be wrong. Screw bags have a different problem. Completely missed photographs account for more defective pixels than incomplete outlines in both runs.
