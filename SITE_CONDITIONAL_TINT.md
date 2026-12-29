# Comparing colors at the same brightness

The [edge review](SITE_TEMPLATE_GAPS.md) left a large error in screw bag 045. A warning around a dark stain also covered much of the undamaged shaft. We aligned the long parts and tried networks trained to find artificial gaps and blurred thread patterns. The networks also responded to reflections and failed to separate the two missed shaft defects from healthy examples. In contrast, the dark material in 045 had an unusual color relative to healthy pixels at similar brightness. This suggested a test that could run without knowing the shape or position of the part.

## What the model learns

The [color review](normal_parts/site_conditional_tint.py) uses the same procedure for every collection. It fits a separate reference from each collection's normal training photos. It does not take a product name, coordinates or defect labels.

1. Sample the normal colors and set aside the brightest 5% when fitting a color direction. Principal component analysis finds the combination of blue, green and red values with the least normal variation. A large change along this direction is unusual even when overall brightness varies.
2. Estimate the mean and standard deviation of this color measurement at each of 256 brightness levels using healthy pixels, including highlights. Interpolate missing levels.
3. Average the color deviation over a 15 by 15 neighborhood, suppressing highlights. Require a peak above 1.25 times the largest absolute response on healthy validation images.
4. To trace the edge, measure each pixel's deviation in standard deviations at its own brightness. Average over a 5 by 5 neighborhood and use a quarter of the strongest local response inside the warning, clipped to 1.4–6 standard deviations. Keep connected regions touching the warning and pointing in the same color direction.

The review preserves warnings larger than 3% of the image. An initial run also replaced 20 pushpin predictions. On whole pins of the wrong color, it traced the colored plastic but excluded the metal needle. Pushpin structural Dice fell from 85.745 / 85.466% to 84.760 / 84.631%. We reused the [existing color safeguard](normal_parts/site_chromatic_shift.py). If the 99th percentile of the range across color channels in healthy photos exceeds 46 levels, the review may fill an empty prediction but cannot replace an existing one. The measured ranges were 200 on pushpins and 31 on screw bags.

## Why brightness matters

We held the detected locations and the outline procedure fixed. For the constant-scale comparisons we used 1.23, the approximate standard deviation of the highlight-suppressed color residuals sampled from normal bags. Pairs show seeds 42 and 7.

| Screw bag comparison | Pooled structural Dice (%) |
|---|---:|
| Previous pipeline | 84.318 / 82.273 |
| One global mean and scale | 82.647 / 80.612 |
| Mean by brightness only | 83.929 / 81.849 |
| Scale by brightness only | 85.079 / 82.966 |
| Mean and scale by brightness | **85.524 / 83.397** |

Fifteen of the sixteen changed bag outlines improved in both runs. Photo 048 lost coverage. The new outline covered 770 of 1,153 annotated pixels, down from 959 and 956. Neither missed shaft defect was recovered.

| Damaged photo | Previous Dice (%) | New Dice (%) |
|---|---:|---:|
| 042 | 72.81 / 72.06 | 90.63 |
| 045 | 60.98 / 59.84 | 83.66 |
| 047 | 47.29 / 48.31 | 88.74 |
| 048 | 80.39 / 83.60 | 78.09 |
| 052 | 50.63 / 52.87 | 81.43 |
| 056 | 56.83 / 59.56 | 86.72 |

The color calculation is deterministic. The two runs differ upstream. Including healthy alarms, predicted structural areas totaled 140,449 and 144,018 pixels. The annotated area was 148,078 pixels. Overlaps were 123,380 and 121,799 pixels.

## Five-product verification

We refit the new review from normal image files for each collection and evaluated all 1,568 photos using the previous evaluation’s in-memory pixel counts as the starting point. We did not retrain the upstream networks. We verified that the reference areas matched and that a separate in-memory bag replay agreed on all 341 predicted areas, annotated areas and overlaps at both seeds. Only the sixteen damaged bags changed. Healthy and logical predictions stayed unchanged.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 85.925 / 85.976 | 86.182 / 86.070 | 85.961 / 85.989 |
| Breakfast box | 85.783 / 86.828 | 87.260 / 86.103 | 86.115 / 86.662 |
| Screw bag | 92.103 / 91.240 | 85.524 / 83.397 | 91.975 / 91.115 |
| Pushpins | 91.545 / 91.168 | 85.745 / 85.466 | 91.447 / 91.073 |
| Splicing connectors | 87.389 / 87.395 | 86.574 / 86.430 | 87.345 / 87.343 |
| All five | 88.769 / 88.689 | 86.830 / 85.953 | 88.578 / 88.425 |

Seed 42 passes all 15 pooled targets. Seed 7 passes 14. Mean combined Dice per defective photo was 68.767 / 68.565%. The runs missed 40 / 41 of 561 logical cases and 113 / 114 of 432 damaged products. The one and five healthy alarms out of 575 were all in screw bags. They contributed 389 / 5,480 false positive pixels. This is a substantial source of the difference between seeds.

This is a statistical color model using hand-selected thresholds. It does not learn component relationships. The wider pipeline still uses specialized checks. The experiment used feedback from benchmark failures and does not establish blind generalization.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --conditional-tint "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--template-gaps` for the preceding configuration.
