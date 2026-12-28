# Learning how rough a healthy surface looks

Of the five categories, damaged breakfast boxes lost the most points when each photo counted equally. On box 072 the [preceding detector](SITE_MOTIF.md) marked 154 or 194 pixels without touching the 1,060 damaged pixels. The damaged patch had a bright rim and a dark center. Healthy stem areas could also have high contrast. A single extreme pixel or a broad color change was a poor way to distinguish the two.

## Healthy supervision

The optional check reuses the [discovered surface](SITE_EXPOSURE.md) and [moving component crops](SITE_INTERIOR.md). Only breakfast boxes supplied an eligible surface in the five collections. We normalize crops to 96 by 96 pixels, subtract a Gaussian blur in each color channel, and average the absolute differences across channels and over a 17 by 17 window. Each of five concentric bands eight pixels wide supplies its maximum response. The outer margin keeps the averaging window inside the crop.

Each healthy crop supplies its own training targets. The network predicts the five expected peaks from the crop's average color using a hidden layer of 24 units. We compare it with a fixed mean for each band and a linear fit. For each predictor and band the largest excess over its prediction on healthy training and validation crops sets the alarm limit.

| Predictor | Validation root mean square error, seeds 42 / 7 |
|---|---:|
| Band averages | 1.288 / 1.287 |
| Linear | 0.925 / 0.924 |
| Neural | 0.910 / 0.906 |

We only reconsider warnings smaller than one averaging window at the original scale, including empty predictions. In each crop that exceeds a limit we trace the connected area above half the strongest offending band's peak, starting at that peak. The union replaces the previous warning if nonempty. This could erase a separate small defect. The bands, window, replacement rule and outline are engineered. Test errors informed development.

## Real-photo replay

We refit the predictors using the earlier learned surfaces and checked the incoming areas of all 275 test boxes. The decision only reads the previous area. Unchanged photos retain their previous counts and replacements are scored directly against the annotation. The other four collections retain their earlier records.

| Predictor | Box 072 Dice | Extra pixels on box 045 | Pooled box structural Dice, 42 / 7 |
|---|---:|---:|---:|
| Previous | 0% | 0 | 87.41 / 87.15% |
| Band averages | 91.50% | 2,448 | 87.38 / 87.11% |
| Linear | 91.46% | 0 | 87.45 / 87.19% |
| Neural | 91.46% | 0 | 87.45 / 87.19% |

The average-only predictor flagged the wrong fruit in box 045. Both color-conditioned predictors avoided that error. They changed only box 072, with 969 correct pixels out of 1,059 predicted in each run. Mean structural Dice per damaged box reached 61.29% and 59.40%. The neural network's lower validation error gave no advantage over the linear model on these photos.

Across all five products the neural replay reduced complete structural misses from 27 and 29 to 26 and 28 of 432. Mean combined Dice across 993 defective photos reached 80.43% and 80.16%. Healthy and logical counts stayed unchanged. All 15 pooled goals still pass. Full end-to-end verification and independent blind evaluation remain open.

## Does this work on smaller patches?

We selected a detected component on each of 102 healthy test boxes and added a disk of random brightness noise with standard deviation 20, shared across channels. The two radii use the same centers. We redetected the components and ran this check alone with empty incoming masks. Hits require at least one correct pixel. Mean Dice includes misses.

| Predictor | Radius 8 hits, 42 / 7 | Radius 8 mean Dice | Radius 16 hits, 42 / 7 | Radius 16 mean Dice |
|---|---:|---:|---:|---:|
| Band averages | 9 / 9 | 2.30 / 2.30% | 102 / 102 | 79.37 / 79.62% |
| Linear | 2 / 2 | 0.64 / 0.64% | 90 / 90 | 70.26 / 70.50% |
| Neural | 2 / 2 | 0.64 / 0.64% | 89 / 88 | 69.26 / 68.78% |

The fixed mean recovered more artificial patches. All three struggled on the smaller disks. A smaller averaging window might improve sensitivity but could also trigger on normal texture. This challenge needs a comparison with separate healthy limits at each scale.

## Reproduction

```bash
python -m normal_parts.site_roughness_check "$BREAKFAST"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --roughness
python -m unittest tests.test_site_roughness tests.test_site_interior tests.test_site_exposure tests.test_site_motif
```

Expected sorted JSON count digests for `roughness_neural` and `roughness_linear` use the [exposure convention](SITE_EXPOSURE.md#fresh-five-product-verification).

| Seed | SHA-256 |
|---|---|
| 42 | `e061044653fc06abe2212c4aa6d9c70cdeb42a6864a03f07f4f5adc47ba4b8e2` |
| 7 | `32a27682449d861d72a33dc4ca3acb035a411819298db044ed3a6e20f6e46792` |

## Recovered five-product scoring

The five-product run started at `d514563` encountered the [mixture flag collision](SITE_MIXED.md#full-evaluator-correction) after fitting the five collections. We retained its fitted models, fitted motif and roughness on healthy images, and rescored all 1,568 photos per seed from the first bottle using the corrected loop from `2e7d611`. Both seeds matched the archived count digests for all 12 checks below.

- [Exposure](SITE_EXPOSURE.md), [neural pair review](SITE_PAIR_REVIEW.md), [dark agreement](SITE_DARK_DETAIL.md) and [neural interior](SITE_INTERIOR.md).
- [Neural curved](SITE_CURVED.md), [mixed fallback](SITE_MIXED.md), [neural furrow](SITE_FURROW.md) and [learned role](SITE_ROLE_MAP.md).
- [Neural missing role](SITE_MISSING_ROLE.md), [neural displacement](SITE_DISPLACEMENT.md), [neural motif](SITE_MOTIF.md) and neural roughness.

The comparison covers sorted truth, intersection and prediction counts. It cannot certify identical mask boundaries. The linear roughness digest was outside this check.
