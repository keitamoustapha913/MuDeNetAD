# Predicting a second dark spot on a moving component

The [dark patch comparison](SITE_DARK_DETAIL.md) left breakfast box 071 blank. A single dark spot can be a healthy stem. Two separated strong spots on the same piece of fruit were unusual. The [earlier spot review](SITE_PIT.md) had already found this example in another pipeline. Here we transfer the idea to the shared detector and test how much prediction helps.

## Finding consistent centers

We fit the [two-appearance network](SITE_EXPOSURE.md) on each healthy collection. Only breakfast boxes supplied an eligible surface in both runs. Its learned scale was 64 pixels and its intensity cutoff was 107. A component can extend past the region where bright tray and dark material alternate. We therefore search within one scale of that region.

We threshold the minimum color channel and apply a median filter. Bright reflections and stems can pierce this mask. Measuring the distance to the nearest boundary then shifts the estimated center away from the hole. We fill enclosed holes **only to locate centers**. The inspector sees the original pixels. We take successive distance maxima at least 0.88 scales deep and suppress neighbors within 1.45 scales. The count is unconstrained.

| Healthy images with three centers | No filling, starts 42 / 7 | Filled, starts 42 / 7 |
|---|---:|---:|
| Training | 275 / 274 of 351 | 345 / 345 of 351 |
| Validation | 48 / 48 of 62 | 62 / 62 of 62 |

The count is a consistency check. It cannot establish that every center is accurate. An earlier search extending 0.8 scales gave 345 / 347 training triples but clipped some maxima near the boundary.

## Learning the relationship

For each center, resize a square of side twice the scale to 96 by 96 pixels. Reuse the separated brightness minima from the earlier spot review. Retain those in the central half-radius so a 24-pixel neighborhood fits inside the crop. A first experiment with classifiers trained on artificial dark patches also flagged an intact stem on healthy 064.

For crops with a minimum, predict the second strongest relative contrast, using zero if there is no second minimum. The inputs are the first contrast, its distance from the crop center and the mean and standard deviation of each color channel in the central square. The model sees summary statistics that can include the second spot. This is a conditional prediction with partial information about the target.

We fit a constant, linear regression and a two-hidden-layer neural network to the same healthy training rows. Each uses its largest positive residual over healthy training and validation as its limit. A warning needs two minima. We outline both with the earlier local brightness rule. We only inspect photos with empty incoming predictions.

| Start | Training / validation rows | Constant RMSE | Linear RMSE | Neural RMSE |
|---|---:|---:|---:|---:|
| 42 | 893 / 162 | 0.09662 | 0.09282 | 0.09212 |
| 7 | 891 / 163 | 0.09656 | 0.09255 | 0.09024 |

Lower root mean square error means better prediction on healthy validation crops. The same validation set contributes to alarm calibration.

## Replay on the five collections

We refit discovery and the new stage for both starts. We reused the preceding per-photo counts for nonempty predictions. Zero predicted area uniquely specifies the incoming mask for every other photo. All three methods changed only breakfast box 071 in both runs. They marked 855 pixels, including 461 of the 550 annotated pixels, for **65.62% Dice**. Healthy alarms and logical predictions stayed unchanged.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Breakfast structural misses | 16 → 15 | 20 → 19 |
| Mean structural Dice per damaged box | 57.68% → 58.41% | 55.84% → 56.57% |
| Pooled box structural Dice | 87.36% | 87.09% |
| Structural misses across five products | 30 → 29 | 32 → 31 |
| Mean structural Dice per damaged photo | 72.15% → 72.31% | 71.83% → 71.98% |

All 15 pooled goals still pass. The neural model had no advantage on real defect outlines here. The search geometry, spot measurements and outline rules are engineered. Benchmark errors informed the design, and the same photo had motivated earlier research. This is a retrospective replay with one additional hit. Fresh end-to-end verification and independent testing remain open.

## Artificial mark challenge

We took all 102 healthy test boxes and selected a detected component at random in each. Using seed 59 we darkened one disk and then added a second opposite the first. The model rediscovered centers after each edit. The inspector ran alone with an empty incoming mask. Hits require any overlap with the edited pixels, so a hit on a pair can cover only one disk.

| Edit | Constant hits | Linear hits | Neural hits | Neural mean Dice |
|---|---:|---:|---:|---:|
| One spot | 3 / 3 | 2 / 3 | 20 / 32 | 6.00% / 8.86% |
| Two spots | 87 / 86 | 75 / 75 | 92 / 94 | 54.31% / 55.67% |

A solitary edit can form a pair with a natural mark. Most single edits were missed. These synthetic marks intentionally probe the assumed pattern and do not estimate sensitivity to arbitrary damage.

## Reproduction

```bash
python -m normal_parts.site_interior_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --interior
python -m unittest tests.test_site_interior tests.test_site_dark_detail tests.test_site_exposure tests.test_site_pit
```

Expected SHA-256 digests of the sorted JSON count dictionaries for `interior_neural`, following the [exposure verification](SITE_EXPOSURE.md#fresh-five-product-verification) convention.

| Seed | Replay digest |
|---|---|
| 42 | `b2a689a38f036ae1946f7dbb159fb732f01662fbf6dfd93521fc7c8ca4196738` |
| 7 | `486f59ad6b511558a3ba3299a51276053e773d436238bacbb9bd410fef5c18d9` |
