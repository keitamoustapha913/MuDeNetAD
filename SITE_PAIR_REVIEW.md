# Can the shared detector recognize an intact pair?

The shared detector highlighted much of one end on healthy connector 048. The separate [pair predictor](RECIPROCAL.md#rechecking-provisional-pair-warnings) accepted its attachment and size measurements. We tested whether this evidence could help the five-product evaluator reject an overly broad alarm.

## Decision procedure

The optional `--pair-review` comparison starts from the `exposure_adjacent` prediction. It runs the same discovery procedure on all five healthy collections. Only connectors yielded a predictable pair in both training starts. The stage takes no product name or coordinates.

1. Fit shared linear and neural predictors using healthy training pairs. Predict each end's height and attachment offset from the intervening color, local poses and the opposite attachment. Calibrate absolute errors on healthy training and validation measurements.
2. Keep any warning smaller than the smallest coarse healthy part. Check that the gap length, color coverage at two thresholds and minimum interior brightness fall within healthy limits.
3. Require a majority of the warning to lie on one part and a majority of that part to be covered. A small mark, a whole-scene warning or an ambiguous measurement stays unchanged.
4. Withdraw the warning only when both measured ends pass the predictor's limits. The linear and neural variants operate independently on the same incoming mask.

The brightness check uses the darkest reduced pixel in each part's filled convex hull, excluding its outermost ring. It keeps holes visible to the check even if segmentation omitted them. The thresholds, overlap criteria and decision to withdraw a warning are engineered. Both models made the same changes here.

## Replay across 1,568 photographs

We started from the per-photo counts verified in [the exposure run](SITE_EXPOSURE.md#fresh-five-product-verification). For each seed we examined every warning large enough to qualify on the eligible collection. We checked stored candidate masks against the incoming predicted area and intersection before the spatial overlap decision. Only healthy connector 048 changed. The linear model also accepted the measurements on logical photo 091, but the mask failed the overlap rule. No detector received annotations as an input.

| Measurement | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| False pixels on connector 048 | 6,448 → 0 | 7,554 → 0 |
| Healthy connector alerts | 1 → 0 | 1 → 0 |
| Healthy alerts across five collections | 12 → 11 | 8 → 7 |
| Connector logical Dice | 94.10% → 94.16% | 94.05% → 94.12% |
| Connector structural Dice | 87.73% → 88.82% | 87.01% → 88.27% |
| Connector combined Dice | 93.81% → 93.88% | 93.74% → 93.81% |
| All products logical Dice | 91.04% → 91.06% | 91.03% → 91.04% |
| All products structural Dice | 86.97% → 87.09% | 86.82% → 86.95% |
| All products combined Dice | 90.68% → 90.70% | 90.64% → 90.66% |

All 15 pooled goals still pass. The improvement comes entirely from avoiding false pixels. Neither the 31 and 33 structural misses nor the zero complete logical misses changed. The figures are a retrospective replay. Matching incoming counts alone cannot prove identical mask geometry.

Expected SHA-256 digests of the reviewed count dictionaries, using the same sorted JSON serialization as the exposure comparison, are `adc7d1426c8a66876534e4c7021f5fbb159b093d759bc1faa208d81b36f0f15b` and `921252172570f014727a7ddf44c356cc82ad7c3d2210fe61bdc5e147fe5114a0` for seeds 42 and 7 respectively.

## Could the review hide actual damage?

We supplied a hypothetical whole-part warning on both sides of 119 healthy test images. We repeated the challenge after blacking out a centered square. Both starts and predictors gave the following withdrawal counts.

| Warning presented to review | Before brightness check | With brightness check |
|---|---:|---:|
| Intact part | 226/238 | 226/238 |
| Cut about half the part width | 0/238 | 0/238 |
| Cut about a quarter of the part width | 66/238 | 0/238 |
| Perfect warning on logical defects | 0/108 | 0/108 |
| Perfect warning on structural defects | 0/85 | 0/85 |

The last two rows use annotations as hypothetical incoming masks only in this diagnostic. The smaller cuts motivated the brightness check and served as a regression test. Different damage, including discoloration or off-center cuts, may still pass the review. The option remains experimental.

## Reproduction

The first command reports the two review variants alongside the existing detector. The second isolates the warning challenge. Its numeric labels 0, 4 and 8 denote the intact example and the two divisors used to compute the cut radius.

```bash
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --pair-review
python -m normal_parts.site_pair_review_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m unittest tests.test_site_pair_review tests.test_reciprocal_verify
```

## Fresh evaluation

A fresh fit and evaluation across all five collections produced 1,568 records per training start. Both review methods reproduced the replay counts for every photo, as checked by hashing the sorted JSON count dictionaries. The incoming exposure baseline also matched [its reference digests](SITE_EXPOSURE.md#fresh-five-product-verification).

| Seed | Linear and neural review SHA-256 |
|---|---|
| 42 | `adc7d1426c8a66876534e4c7021f5fbb159b093d759bc1faa208d81b36f0f15b` |
| 7 | `921252172570f014727a7ddf44c356cc82ad7c3d2210fe61bdc5e147fe5114a0` |

This process loaded the review before the interior brightness check was added. The cut challenge above tests that additional check separately. Identical counts cannot establish identical pixel locations.
