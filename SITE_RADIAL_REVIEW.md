# Finding extra parts at unfamiliar sizes

After the [color and texture check](SITE_COLOR_SUPPORT.md), the detector still missed a small extra part in 070. In 079 it found part of a larger object in one run and missed it in the other. In 072 an extra part resembled ordinary inventory but had a strongly repeating edge. The earlier warning covered several parts.

## Two ways to question an inventory

The [optional review](normal_parts/site_radial_review.py) reuses the compact part detector and its template discovered from healthy images. Only screw bags supplied this fitted inventory in the five collections.

When the detected count matches the expected count, we mask out known centers. We search for a copy of the template at four scales away from its usual size. At each scale we keep the strongest match and sample brightness along 128 directions from its center. We compare each direction with the average profile of the healthy template. We require both the template match and the mean directional correlation to exceed their healthy validation maxima at the same candidate. Template limits are separate for each scale, while the directional limit spans all four scales.

When the detector reports surplus parts and the warning area still matches the compact inventory warning, we instead compare textures. We measure how brightness repeats around each detected center using angular Fourier magnitudes. We average across radii and compare the log magnitudes with the healthy training mean. The score averages the four largest increases. A part must exceed the maximum score among the expected top detections in healthy training and validation photos. A match in warning area does not prove that earlier processing preserved the exact mask.

We compare three ways of drawing a band around the selected center. The first takes its width from the healthy template, the second uses half the observed peak contrast, and the third uses Otsu's threshold on the observed radial brightness profile. We keep the contiguous band surrounding the brightest radius. If we cannot find both edges in the photo, we fall back to the template. The scale choices, angular features and band geometry are engineered assumptions. This is a hybrid experiment.

## Screw-bag comparison

Pairs show seeds 42 and 7. Mean Dice includes all 82 damaged bags. The two single-check controls use the healthy template outline.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Incoming | 81.063 / 80.590 | 70.038 / 69.708 | 6 / 6 | 1 / 0 |
| Template match alone | 77.943 / 72.881 | 68.812 / 65.479 | 8 / 11 | 11 / 14 |
| Directional correlation alone | 78.273 / 78.806 | 68.260 / 68.806 | 8 / 7 | 4 / 3 |
| Both at the same scale | 81.422 / 81.261 | 71.192 / 71.790 | 5 / 4 | 1 / 0 |
| Add angular texture review | 81.970 / 81.855 | 71.662 / 72.336 | 5 / 4 | 1 / 0 |
| Measure half peak contrast | 82.085 / 81.803 | 71.893 / 72.328 | 5 / 4 | 1 / 0 |
| Adaptive threshold | 82.142 / 81.926 | 71.965 / 72.486 | 5 / 4 | 1 / 0 |

Only three photos changed in the final comparison. Dice on 070 reached 91.78% from zero in both runs. On 072 it rose from 37.08% and 36.29% to 77.33%. On 079 it rose from 64.85% and zero to 90.82% and 94.95%. No logical or healthy rows changed. Structural localization remains below 85%.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --radial-review
```

The comparison reused the fitted upstream models and predictions, recomputed healthy calibration and checked all seven variants against independently counted labels and ground-truth areas for 1,568 photos per seed. The photos are shared across seeds. We inspected benchmark errors during development, so these results require independent validation.
