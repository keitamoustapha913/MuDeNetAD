# How much of the material actually changed?

On bottle 050 the [previous detector](SITE_TURN.md) highlighted 47,366 pixels. The annotated change occupied 21,514. On 047 a stain covering 3,095 pixels produced warnings of 22,800 and 25,232 pixels. A single warning about the product's composition could spread well beyond a local color change.

## Learning the difference

The [normal material model](TINT.md) compares the average appearance of groups discovered from healthy images. It identifies where product varieties differ and excludes moving parts using their own alignment. A widespread color change with the material still present gets the extended material outline. A widespread change that could mean missing contents keeps its previous warning.

For local changes we use [PixelNet](VARIANT_RESIDUAL.md), trained on artificial changes to normal crops using a separate normal reference for each appearance group. We require an existing warning, normal component match scores and movement within validation limits. The distance between the independently located drawing and its surroundings must also be within the normal range. The drawing's appearance itself can change.

* When the print looks normal or the material check also reports a change, consider PixelNet's connected region. Use its more confident core when the region exceeds twice the existing warning or when there is a material change and the core covers less than half the larger of the two proposed areas.
* If neither surface nor material evidence is present but print evidence exceeds twice the normal limit, prefer the print mask when it is less than half the earlier size.
* When all three checks are quiet, remove an unsupported warning only above the largest count of unusually colored material pixels on healthy validation images. This was 680 pixels in both fits. Clearing smaller masks lost a real 129-pixel warning on 084.

The alignment limits and color references are learned. The selection rules and multipliers are engineered. Area comparisons do not guarantee that two masks overlap. Only bottles qualified for the existing independent detail tracker in this five-product evaluation.

## Bottle benchmark

Scores are pooled Dice percentages, with seeds 42 and 7 in that order. Misses count damaged photos with no correctly marked pixels out of 94.

| Method | Logical | Structural | Combined | Structural misses |
|---|---:|---:|---:|---:|
| Previous | 85.26 / 85.32 | 74.82 / 73.38 | 83.96 / 83.77 | 9 / 14 |
| Widespread color changes alone | 85.26 / 85.32 | 76.93 / 75.40 | 84.30 / 84.10 | 9 / 14 |
| Also consider neural surface regions | 85.88 / 85.99 | 83.34 / 83.40 | 85.75 / 85.81 | 9 / 14 |
| Also reconsider print and clear all unsupported warnings | 86.11 / 86.17 | 85.89 / 85.81 | 86.08 / 86.13 | 10 / 15 |
| Keep small warnings and always use the wide surface mask | 86.09 / 86.16 | 85.02 / 85.28 | 85.95 / 86.04 | 9 / 14 |
| Keep small warnings and select the surface extent | **86.11 / 86.17** | **85.91 / 85.82** | **86.08 / 86.13** | **9 / 14** |

Each run changed 38 structural records, 31 logical records and one healthy record. The false alarm on 074 disappeared. One of 94 healthy bottles still triggered a warning. Mean structural Dice rose from 67.15% and 62.46% to 71.28% and 68.12%. Mean logical Dice rose to 84.13% and 84.18%, with no complete logical misses.

On 050 the first run now marked 14,911 pixels, of which 14,851 were correct. It lost 5,428 correct pixels while removing 27,027 false positives. On 047 it retained just 877 correct pixels. These remain incomplete outlines.

## All five products

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Breakfast box | 86.96 / 86.97 | 86.19 / 85.92 | 86.82 / 86.82 |
| Splicing connectors | 93.60 / 93.60 | 86.23 / 85.43 | 93.24 / 93.20 |
| Pushpins | 91.99 / 91.99 | 85.11 / 85.35 | 91.89 / 91.90 |
| Screw bag | 84.30 / 84.30 | 75.69 / 74.51 | 84.14 / 84.16 |
| Juice bottle | 86.11 / 86.17 | 85.91 / 85.82 | 86.08 / 86.13 |
| Pooled | 87.92 / 87.93 | 85.45 / 85.07 | 87.70 / 87.71 |

Both runs pass 14 of 15 thresholds. Screw-bag structural Dice remains below 85%. Pooling hides 88 and 89 complete structural misses across 432 damaged images. The mean per damaged image is only 60.18% and 60.30%. Benchmark feedback informed the design, so independent generalization remains unverified.

## Reproduction

Run `python -m normal_parts.site_liquid_results` and `python -m unittest tests.test_site_liquid tests.test_site_print tests.test_site_turn`. The live entry point is `normal_parts.site_liquid.inspect` after the turn stage. Replay uses existing per-photo counts from the site anchor, imprint, tint and variant residual experiments. Selection receives predictions and calibration statistics only.

For each seed use `python -m normal_parts.variant_residual_check SEED ROOT OUT_DIR grouped` and `python -m normal_parts.tint_check ROOT SEED OUT_DIR` with a bottle dataset root and existing output directory. Compare against the grouped and tint archives respectively.

Both fresh PixelNet fits reproduced the saved calibration limits and all 330 candidate records per seed. Reusing the fitted group references with freshly learned landmarks also reproduced both tint archives exactly. The other four products use their prior saved predictions.
