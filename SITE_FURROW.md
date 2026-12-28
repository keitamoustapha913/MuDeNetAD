# How dark should a narrow line be on this surface?

The [mixed shape comparison](SITE_MIXED.md) improved sensitivity to artificial marks but left breakfast box 065 blank. Its cut has a dark opening and a light edge. Ranking patches by darkness or general texture change put several healthy stems and natural folds above this cut. Comparing a narrow line with both sides of it gave a stronger signal.

## Learning on intact components

We reuse the [learned surface and moving centers](SITE_INTERIOR.md). Only breakfast boxes supplied an eligible surface across the five products. For each normalized crop we take the brightest channel at every pixel and lightly blur it. We rotate the crop in 10-degree steps over half a turn. In each orientation we compare a pixel with the dimmer of two pixels equally far above and below it, trying distances of 2, 3 and 4 pixels. A single step edge gives little response because only one side is brighter. We average positive contrast over 15 by 3 pixels and retain the strongest interior response.

Three predictors estimate this contrast from healthy crops. A constant uses the training mean. Linear regression and a neural network with hidden layers of 24 and 16 units use the colors, brightness and variation on either side and around the ends of the candidate. Finding the candidate already uses the observed contrast. The task measures how unusual that selected response is in context.

We trigger when observed minus expected contrast exceeds the largest healthy training or validation residual. For an empty incoming prediction, we follow connected changes in color near the response, including both bright and dark pixels. The search geometry, thresholds and projection rules are engineered. We tried different line lengths, sampling distances, brightness definitions and outline widths while examining benchmark errors. Real annotations enter evaluation only. The development process is retrospective.

| Healthy validation error, lower is better | Seed 42 | Seed 7 |
|---|---:|---:|
| Constant RMSE | 9.70 | 9.70 |
| Linear RMSE | 6.45 | 6.52 |
| Neural RMSE | 5.50 | 5.86 |

The neural model reduced prediction error on healthy crops in both starts. Those same validation crops also help set the alarm limits.

## Five-product replay

We fit the new predictors from healthy photos and replayed the [previous fallback](SITE_MIXED.md#real-photo-replay) counts. A zero predicted area identifies a completely empty incoming mask. Every nonempty prediction passes through intact. The four collections without an eligible surface retain all previous counts.

All three methods changed only box 065 in both runs. The detector marked 685 pixels, including 573 of the 746 annotated pixels, for **80.08% Dice**. The simpler controls recovered the same defect. Running this stage alone on all 102 healthy test boxes also gave zero alarms.

| Neural result | Seed 42 | Seed 7 |
|---|---:|---:|
| Structural misses on 90 boxes | 14 → 13 | 18 → 17 |
| Mean structural Dice per damaged box | 59.38% → 60.27% | 57.50% → 58.39% |
| Pooled box structural Dice | 87.41% | 87.15% |
| Structural misses on 432 damaged products | 28 → 27 | 30 → 29 |
| Mean structural Dice per damaged product | 72.51% → 72.69% | 72.17% → 72.36% |
| Mean Dice across 993 defective photos | 80.02% | 79.75% |

All 15 pooled goals still pass. The mean over individual defective photos is near 80% and varies across starts. A full rerun of this stage in the complete pipeline and a blind evaluation remain open.

## Artificial marks

We ran the stage by itself on the [same artificial edits](SITE_CURVED.md#where-the-network-fails) to 102 healthy test boxes. Each cell gives starts 42 and 7. A hit means any overlap. One disk of a pair is sufficient.

| Predictor | Single disk hits | Paired disk hits | Bent line hits | Mean bent line Dice |
|---|---:|---:|---:|---:|
| Constant | 0 / 0 | 0 / 0 | 35 / 35 | 19.57% / 19.57% |
| Linear | 3 / 3 | 4 / 4 | 35 / 35 | 19.38% / 19.38% |
| Neural | 8 / 5 | 13 / 6 | 39 / 38 | 21.63% / 21.06% |

The neural model helped on these artificial edits. Most edits still went undetected by this stage alone. No incremental advantage over the simpler controls has been demonstrated on real defects.

## Reproduction

```bash
python -m normal_parts.site_interior_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --furrow
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --furrow
python -m unittest tests.test_site_furrow tests.test_site_mixed tests.test_site_curved tests.test_site_interior tests.test_site_scar tests.test_site_exposure
```

Expected SHA-256 digests of the sorted JSON count dictionaries for `furrow_neural`, using the [exposure verification](SITE_EXPOSURE.md#fresh-five-product-verification) convention.

| Seed | Replay digest |
|---|---|
| 42 | `d8c02a9086cc6159766fd68aab12f283723d9bf18ca59ec84b61df7627ae53c6` |
| 7 | `6b99c0fda33eaa60429d379c03fbd06fa218a52e6ee1339ccf9ca65382367515` |
