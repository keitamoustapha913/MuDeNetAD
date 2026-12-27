# When should several surface networks change an earlier warning?

On damaged breakfast box 021, the second pair of [overlay predictors](SITE_FILM.md) marked the wrong area. A larger proposal could replace the earlier correct warning. One pair produced 1,922 units of positive score on that component. The other produced only 239. On box 013 both pairs produced more than 4,400. We investigated whether disagreement between networks helps identify unreliable warnings.

## Separating the decision from the outline

We use the four surface networks with starting seeds 42, 7, 13 and 31. At each pixel we sort the four outputs so the new classifier cannot identify a network by its position in the input. It also sees three neighborhood averages and two summaries of the whole component. A small neural network learns to predict altered pixels on healthy crops and artificial changes.

We compared training on translucent strips alone with training on strips and ellipses. The mixed training set contains more examples and uses a wider range of opacities, so this comparison cannot isolate shape alone. Training uses healthy examples. Artificial changes on healthy validation images set two limits.

1. Total positive score must exceed both the healthy maximum on reliable training and validation crops and the tenth percentile on artificial changes.
2. Among synthetic validation examples that pass the first check, we find the fifth percentile of peak scores. We require a stronger peak at inspection time.

We apply the existing check for plausible component locations. Once a component passes, the average of the four original surface maps supplies its outline. Directly using the classifier's output tended to shrink the outline. The main classifier uses seed 42. A separate classifier uses seed 7. Both use the same surface predictions.

The review starts from the [same incoming predictions](SITE_ZONE.md) as the previous experiment. It still accepts only larger proposed masks. It has no direct comparison with the pixels of the earlier warning. The rejection on 021 comes from the evidence within the new proposal.

## What changed on the benchmark?

| Method | Mean structural Dice per damaged box, run 42 | Run 7 |
|---|---:|---:|
| Previous primary pair | 56.35% | 58.70% |
| Average of four, strip calibration | 56.36% | 58.72% |
| Neural outline, strip training | 56.31% | 58.67% |
| Average of four, mixed calibration | 54.83% | 57.09% |
| Neural outline, mixed training without peak check | 56.48% | 58.33% |
| Neural check and averaged outline | 57.63% | 59.40% |
| Same check with four fresh surface networks | 57.65% | 59.42% |

The mixed classifier without a peak check flagged healthy box 044 and replaced the earlier warning on 021. The selected review did neither. Across the two incoming runs it changed six damaged boxes. Five outlines improved, and box 070 slipped from 89.57% to 88.96% Dice.

| Box | Previous Dice, runs 42 / 7 | Updated Dice | Fresh surface networks |
|---|---:|---:|---:|
| 013 | 92.22% / 92.22% | 92.79% | 93.82% |
| 036 | 88.11% / 88.11% | 88.15% | 86.00% |
| 046 | 3.25% / 56.23% | 85.93% | 89.02% |
| 048 | 83.68% / 83.68% | 84.74% | 84.13% |
| 053 | 38.84% / 38.84% | 70.57% | 70.98% |
| 070 | 89.57% / 89.57% | 88.96% | 88.95% |

On 053 the replacement contained 1,708 pixels, only ten more than the earlier mask. The classifier trained with seed 7 did not approve this replacement with the original surface networks. A fixed sigmoid cutoff of 0.99 produced the same accepted changes as the main classifier. This sensitivity and the continued larger-mask rule limit the conclusion.

The additional surface networks use seeds 17, 23, 37 and 53. They replace the four original surface predictors at evaluation while keeping the same landmark detector, classifier weights and calibration. This tests sensitivity to initialization within one category. It does not establish transfer to new products. Only breakfast boxes qualified for this review. Benchmark errors informed the design.

The two incoming runs retained 31 and 27 complete physical misses across 432 damaged products. Each flagged nine of 575 healthy products. No logical prediction changed.

## Reproduction

Use the extracted roots in this order. The first command trains the main models and checks the archived counts. The second additionally trains four fresh surface networks. The third combines earlier archived counts, verifies annotation areas and checks sensitivity to removing one photo.

```bash
roots=(juice_bottle breakfast_box screw_bag pushpins splicing_connectors)
python -m normal_parts.site_quorum_check "${roots[@]}"
python -m normal_parts.site_quorum_check --extra "${roots[@]}"
python -m normal_parts.site_quorum_results "${roots[@]}"
```

For inference call `Combiner.learn(train, val)` and, on eligible collections, `model.refine(image, previous_mask)`.
