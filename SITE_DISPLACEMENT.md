# Is a matching part in the wrong place?

Five logical bottle warnings each covered 49,157 pixels in the [previous replay](SITE_MISSING_ROLE.md). Two bottles had a displaced fruit label. The other three had missing liquid or incompatible appearances. Replacing all five warnings with small label outlines could lose much of the real defect.

## Learning from healthy photos

This optional stage runs when [moving frames and surrounding material](SITE_BLEND.md) have been discovered and multiple appearances recur in training. Each healthy photo supplies two observations.

* Search the aligned image for the strongest match among the learned upright part templates. Its index gives a provisional identity and its location gives a position.
* Measure the median color over the learned material core. A linear classifier and a small neural network with 12 hidden units each learn to predict the provisional identity from three color channels.

The classifiers use healthy training images only. The union of healthy training and validation footprints describes the space the part usually occupies. We also retain the range of positions and the weakest healthy match score.

The check considers warnings at least as large as the learned material area. For a reliable match outside the healthy position range, the position control marks the union of the usual space and the observed footprint. The new outline must intersect the warning. The two classifiers each allow that replacement only when the predicted and observed identities agree.

No product names, fruit labels or fixed image coordinates enter this decision. The color statistic, template search, size gate, position limits and outline rule are engineered. A simultaneous second defect could be erased. A classifier can also be confident on an unfamiliar color.

## Reproduction

```bash
python -m normal_parts.site_displacement_check "$JUICE"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --displacement
python -m unittest tests.test_site_displacement tests.test_site_missing_role tests.test_site_blend tests.test_site_imprint
```

## What changed

We refit the bottle models using 335 healthy training photos and 54 healthy validation photos for each seed. Both predictors matched all 54 validation template identities in both runs. Pairing these colors with every different template identity from the same validation collection gave 1,888 incompatible ordered pairs. Neither classifier accepted any. These are combinations of the same observations at the feature level. They do not measure performance on 1,888 independent photos.

For the replay we checked the incoming area on all 330 bottle photos. Five exceeded the learned material area of 44,212 pixels. We reconstructed those five incoming masks by mapping the learned support back into each photo. Areas and intersections matched all preceding counts for both training starts. The other four collections retained their earlier counts. A fresh five-product run is required to verify the whole chain.

| Logical bottle | Earlier Dice | Position alone | Linear or neural agreement |
|---|---:|---:|---:|
| 028 | 70.78% | 22.35% | 70.78% |
| 053 | 52.52% | 93.99% | 93.99% |
| 056 | 55.71% | 96.40% | 96.40% |
| 120 | 72.19% | 22.26% | 72.19% |
| 140 | 72.41% | 22.94% | 72.41% |

The table is identical for both seeds. The two revised warnings covered 20,143 and 20,255 pixels. Both overlaps increased while the extra markings shrank. The other three matches also fell outside the healthy position range. Checking identity prevented all three harmful replacements. The linear model matched the neural model, so this comparison establishes no advantage for a hidden layer.

| Bottle results, seeds 42 / 7 | Pooled logical Dice | Mean logical Dice | Pooled combined Dice |
|---|---:|---:|---:|
| Previous | 83.34 / 83.46% | 84.58 / 84.73% | 83.78 / 83.85% |
| Position alone | 82.76 / 82.88% | 84.12 / 84.26% | 83.29 / 83.35% |
| Linear or neural agreement | 84.11 / 84.24% | 85.16 / 85.30% | 84.45 / 84.52% |

Across all five products the replay retained all 15 pooled goals. Mean combined Dice on 993 defective photos reached 80.2762% and 80.0035%. The second result is barely above 80%. Structural and healthy predictions were unchanged. Benchmark errors motivated this experiment. Independent evaluation is still needed.

Expected sorted JSON count digests for both `displacement_linear` and `displacement_neural` follow the [exposure convention](SITE_EXPOSURE.md#fresh-five-product-verification).

| Seed | SHA-256 |
|---|---|
| 42 | `50a2f57a69d6443ac6d6318a2524ccccec150be76d5dafb3277d2555a8b2f6a0` |
| 7 | `608b2b166305e6645d7e2843f618dbe57371b266f2288d79e05ce01bb2515fb1` |
