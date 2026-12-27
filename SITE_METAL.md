# Separating a bright patch from unexpected material

The [unexplained texture check](SITE_UNEXPLAINED.md) found part of an extra object in screw-bag photo 062. In photo 031 a different error dominated. A warning of 4,815 pixels covered 855 of the 929 marked pixels. Most of the warning extended beyond the damage.

## Two sources of normal evidence

The [aligned appearance model](MOBILE_GLARE.md) estimates the usual shaft profile from healthy elongated components. A sharp glint can leave a dark strip beside it. Brightness across the full central band raises the minimum intensity. We compare the strongest such response to the maximum from training and validation and project the bright interval using the learned width.

The [insertion network](MOBILE_COPY.md) practices finding objects copied from normal bags. We compare its internal features to their normal distribution outside the expected parts. For each of four training percentiles (97, 99, 99.9 and 99.99), we measure how many unusual cells cluster together and compare with the largest cluster on normal validation images.

* A bright interval can fill a blank. Shrinking a warning also requires an unusual cluster at the 99.9th percentile. The two signals need only occur in the same photograph and could refer to different objects.
* Otherwise require at least the minimum normal agreement between the projected and segmented parts. When all four clusters exceed their limits and the 99th-percentile outline exceeds the prior area, use the convex hull of the 99.9th-percentile cluster.
* For remaining blanks, use the 99th-percentile cluster if it exceeds its validation maximum.

The decision order and levels remain engineered. The earlier segmentation assumes two elongated landmarks. Failure to localize them can confuse both models.

## Results on screw bags

| Method | Structural Dice, seed 42 | Seed 7 |
|---|---:|---:|
| Previous | 67.07% | 65.84% |
| Shrink on brightness alone or fill blanks | 68.45% | 64.57% |
| Confirm shrinkage with unusual features | 68.45% | 67.50% |
| Feature proposals without bright intervals | 67.65% | 66.70% |
| Combined | **69.87%** | **68.94%** |

On photo 031 the revised warnings contained 1,081 and 916 pixels with 861 and 791 correct. On 062 the detector recovered 4,550 and 5,206 of 5,876 pixels, up from 1,492 and 1,866.

Both runs reduced complete physical misses from 31 to 29 out of 82. Mean structural Dice per damaged photo reached 47.33% and 47.81%. Logical misses fell from eight to six and six to five out of 137. Both runs recovered some of the marked area in logical photo 064. Logical Dice reached 84.30% in both runs. The 9 and 12 false alarms on healthy bags were unchanged. No other category changed. Both runs still pass 13 of 15 pooled targets.

The test benchmark informed development, so these results need independent validation.

## Reproduction

Run `python -m normal_parts.site_metal_results` for the comparisons. The live entry point is `normal_parts.site_metal.inspect`. To regenerate the independent candidates, run the following for both seeds using separate output directories and the screw-bag dataset.

```bash
python -m normal_parts.mobile_glare_check ROOT BRIGHT_DIR 42
python -m normal_parts.mobile_copy_check ROOT COPY_DIR 42
```

Fresh fits reproduced both sets of normal calibration records and all 341 candidate count records per check and seed (1,364 comparisons). This verifies measured areas and intersections, not pixelwise identity.
