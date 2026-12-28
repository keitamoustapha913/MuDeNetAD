# Finding narrow marks along a connection

The [previous replay](SITE_PALLOR.md) missed two thin marks covering only 45 and 53 pixels. Both crossed a short stretch of a colored connection. A large color change could be ordinary on one type of connection and unusual on another. We tested the effect of learning separate normal limits while keeping the pixel measurement fixed.

## Learning on healthy examples

The earlier [wire inspection](SITE_WIRE_REVIEW.md) follows the center of the thin span between two discovered supports. We reuse that path and sample its cross section. Only splicing connectors supplied the eligible link model in the earlier five-product runs. The new stage takes no product names, absolute positions or named colors.

* Group the median colors of the traced strips using the existing appearance clustering procedure. It selected three groups, each with 120 training and 20 validation photos in both starts.
* Measure the difference between the largest and smallest channel at each pixel. Average along the connection over one sampled strip width. Here the width was nine pixels.
* At each interior position compare this color spread with the average on either side, one quarter of a sampled width away. The linear and neural regressors also receive the typical spread for that transverse position along the strip. They predict the central spread from healthy examples. The neural regressor uses a hidden layer with 24 units.
* Ignore the first and last two strip widths where the supports can enter the view. Calibrate each score using its maximum on the healthy training and validation strips in the corresponding color group.

For the pooled control, the direct comparison uses the largest limit across all groups. The agreement check requires both the direct and neural scores to exceed their group limits at the same location. Only previously empty warnings are eligible.

To draw the outline we compare the color spread averaged over three adjacent samples with the median along the strip. Starting from the strongest alarm, trace the connected pixels above a quarter of its local drop and within two strip widths along the connection. Project the result back through the centerline. The sampling, margins, score thresholds and tracing rule are engineered. Test errors informed development.

## What changed on real photos?

With a shared limit the direct score had to exceed 56.22. The learned group containing both missed examples had a limit of 23.61. Their peaks were 38.06 and 43.67. Both training starts produced the same comparison.

| Method | Connector 001 | Connector 004 | New healthy alarms out of 119 |
|---|---:|---:|---:|
| Direct, pooled limit | 0% | 0% | 0 |
| Direct, per group | 80.00% | 87.50% | 0 |
| Linear, per group | 80.00% | 87.50% | 2 |
| Neural, per group | 80.00% | 87.50% | 2 |
| Direct and neural agreement | 80.00% | 87.50% | 0 |

On 001 the revised mask covered 32 of 45 annotated pixels with 35 predicted. On 004 it covered 42 of 53 with 43 predicted. **Learning separate normal limits explains the real improvement.** The direct comparison and agreement produced identical counts. The neural model alone added warnings on healthy connectors 076 and 111.

We refit the new stage using the previously learned link models and freshly traced paths and evaluated every incoming empty connector mask for both starts. We retained earlier records on nonempty predictions and on the other collections. No healthy or logical predictions changed under agreement.

| Metric, seeds 42 / 7 | Previous | Agreement |
|---|---:|---:|
| Mean structural Dice per damaged connector | 68.76 / 68.42% | 70.73 / 70.39% |
| Completely missed damaged connectors | 9 / 8 | 7 / 6 |
| Completely missed damaged products out of 432 | 24 / 26 | 22 / 24 |
| Mean structural Dice across 432 damaged products | 73.31 / 72.97% | 73.70 / 73.36% |
| Mean combined Dice across 993 defective photos | 80.61 / 80.33% | 80.78 / 80.50% |

All 15 pooled goals still pass. The pooled structural score across five products changed by less than 0.002 percentage points in each run. These small defects illustrate why we also report per-photo performance.

## Controlled color loss

On each of 119 good test photos we inserted one three-pixel-wide mark running along the detected path for two sampled widths. We moved each channel halfway or three quarters toward that pixel's mean intensity, then reran tracking and scoring from the edited image. Each method received an empty incoming mask. Hits require at least one correct pixel and mean Dice includes misses.

| Method | Halfway hits | Halfway mean Dice | Three-quarter hits | Three-quarter mean Dice |
|---|---:|---:|---:|---:|
| Direct, pooled | 79 / 79 | 59.55 / 59.55% | 91 / 91 | 68.08 / 68.08% |
| Direct, per group | 115 / 115 | 84.94 / 84.94% | 111 / 111 | 81.79 / 81.79% |
| Linear | 110 / 109 | 80.35 / 79.60% | 111 / 111 | 81.54 / 81.54% |
| Neural | 116 / 116 | 84.79 / 84.79% | 111 / 111 | 81.56 / 81.56% |
| Agreement | 114 / 114 | 83.94 / 83.97% | 111 / 111 | 81.56 / 81.56% |

For the group containing the real misses, the halfway challenge improved from 0 of 40 to 36 of 40 with the direct per-group limit. The other two groups remained at 39 of 39 and 40 of 40. Greater color loss did not always improve localization. These tests cover short interior marks and do not establish robustness to other damage or unfamiliar products.

## Reproduction

```bash
python -m normal_parts.site_cross_section_check "$CONNECTORS"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --cross-section
python -m unittest tests.test_site_cross_section tests.test_site_correspond_flags tests.test_site_pallor tests.test_site_wire_review
```

Expected sorted JSON count digests for `section_flanks` and `section_agreement` use the [exposure convention](SITE_EXPOSURE.md#fresh-five-product-verification). Blind evaluation remains open.

| Seed | SHA-256 |
|---|---|
| 42 | `e5a16aca1c5432d9de35fa372cd047e23be62ca0cdb388a9a37d32a10063d51e` |
| 7 | `aee433c7f1648e196b604e6c1b7d68d550c2124023cc1092cf674aa74e6e8d03` |

## Fresh five-product verification

A fresh run started at `483de85` refitted from healthy images and scored all 1,568 photographs per seed. The two count digests above matched for both the flank and agreement variants. The pooled control matched [the earlier joint color check](SITE_PALLOR.md), and the other 13 preceding comparisons through [grain agreement](SITE_GRAIN.md) matched their archives. Each digest covers sorted per-image counts of annotated, intersecting and predicted pixels. It does not determine the exact shape of the mask.

All 15 pooled localization targets passed at both seeds. Pairs below show 42 / 7. Pooled scores include healthy false positives. A complete miss means zero annotated pixels overlapped the prediction.

| Product | Logical Dice | Structural Dice | Combined Dice | Structural misses | Healthy alarms |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 85.03 / 85.16% | 86.11 / 86.36% | 85.26 / 85.33% | 1 / 1 | 1 / 0 |
| Breakfast box | 88.82 / 88.77% | 87.45 / 87.19% | 88.57 / 88.47% | 12 / 16 | 6 / 5 |
| Screw bag | 94.81 / 94.76% | 85.15 / 85.78% | 94.63 / 94.59% | 2 / 1 | 4 / 2 |
| Pushpins | 92.00 / 92.00% | 85.33 / 85.22% | 91.90 / 91.90% | 0 / 0 | 0 / 0 |
| Splicing connectors | 94.16 / 94.12% | 88.85 / 88.30% | 93.88 / 93.81% | 7 / 6 | 0 / 0 |

No logical defect was completely missed on the 561 logical photographs. The 432 structural photographs still included 22 / 24 complete misses. These results belong to the hybrid detector. The newer learned site discovery experiments are evaluated separately.
