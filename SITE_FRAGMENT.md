# Finding extra objects among moving parts

The [previous detector](SITE_LIQUID.md) missed a small extra screw in photo 065 and a dark threaded part in 077. In 080 it highlighted 5,291 pixels in the first run for a 2,372-pixel defect. Extending every warning would make the last error worse.

## Two sources of evidence

The [normal routing check](SITE_ROUTE.md) selected only screw bags for mobile inspection. We reuse the recurring patch found in healthy images.

* The [outline network](MOTIF_ZOOM.md) learns with simulated changes in shape and appearance. It predicts the visible material of enlarged parts, including the edges around an opening. A fixed template scored worse than the earlier detector in both runs.
* The [texture check](MOBILE_FRAGMENT.md) looks for material left after accounting for the expected inventory. A dark patch needs good agreement on the expected elongated parts and an empty prior warning. A separate check looks for an unusually strong extra candidate near a small unexplained patch.

For the first check we require an existing warning. A match stronger than every validation match can replace it. A match above the 90th percentile can also qualify when its scale exceeds the upper quartile of validation scales and the previous area differs from the neural area by at most the number of pixels in its two-pixel border. This uses the estimated visible area instead of the square around the part. The median scale of 1.375 allowed a false alarm to grow on healthy bag 102 in the second run. The upper quartile of 1.875 prevented it.

For the second check we use the broader feature region for dark material. For an extra candidate we take the narrower region when the old warning is smaller than the unexplained patch. Otherwise we expand the patch by three pixels. These rules and percentiles are engineering choices. The area checks do not establish that the masks overlap.

## Results on 341 screw bags

Each pair gives seeds 42 and 7. Mean Dice gives each of 82 damaged images equal weight.

| Experiment | Structural Dice | Mean structural Dice | Complete misses |
|---|---:|---:|---:|
| Previous | 75.69 / 74.51 | 58.59 / 58.77 | 18 / 19 |
| Fixed enlarged template | 73.24 / 71.25 | 58.55 / 58.39 | 18 / 19 |
| Neural outline without expansion | 77.10 / 74.63 | 59.32 / 59.13 | 18 / 19 |
| Expanded outline, strongest matches only | 77.57 / 75.35 | 59.55 / 59.33 | 18 / 19 |
| Expanded outline without scale confirmation | 76.39 / 73.80 | 57.65 / 57.28 | 20 / 21 |
| Expanded outline with scale confirmation | 78.16 / 75.82 | 59.65 / 59.42 | 18 / 19 |
| Leftover texture alone | 76.66 / 75.36 | 60.70 / 60.72 | 16 / 17 |
| Both checks | **79.12 / 76.66** | **61.76 / 61.36** | **16 / 17** |

In 065 the new mask covered 1,492 and 1,615 of the 1,699 marked pixels. In 077 it covered 982 and 960 of 1,197. Some tighter predictions lost detail. In 074 the first run reduced the warning from 1,653 to 768 pixels and lost 124 correct pixels.

The selected version changed ten and nine damaged photographs. Logical and healthy predictions were unchanged, as were the other four products. The experimental pipeline still meets 14 of 15 pooled thresholds. Benchmark errors informed these decisions and the number of changed examples is small.

## Reproduction

Run `python -m normal_parts.site_fragment_results` and `python -m unittest tests.test_site_fragment`. The live entry point is `normal_parts.site_fragment.inspect` after the material stage. Run `python -m normal_parts.site_fragment_check BAG_ROOT` to verify the additional validation measurements.

To refit the two models run `python -m normal_parts.motif_zoom_check BAG_ROOT OUT_DIR SEED` and `python -m normal_parts.mobile_fragment_check BAG_ROOT OTHER_DIR SEED` with different output directories for each model and seeds 42 and 7. Compare each set of records against its corresponding archive.

Both fresh fits of each model matched their calibration data and all 341 candidate records per run exactly. A separate fit reproduced all 60 validation score and scale pairs. Other collections use the previous archived predictions.
