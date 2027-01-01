# Learning where a structure should remain visible

The [direction experiment](CONTEXT_DIRECTION.md) still left 13 of 91 logical pushpin cases without any correct overlap. The missing features were dividers. An inventory check can count the contents of every compartment correctly even when the structure separating two compartments has disappeared.

## A shared spatial check

We fit the same procedure independently on healthy images of each product. There is no grid, product identifier or list of expected divider positions in this check. It uses a long edge of 320 pixels. Two rounds of translation alignment update a mean reference. Alignment searches within four percent of the shorter dimension. It does not account for rotation or scale change.

The darkest color channel measures brightness shared across channels. The model sees each pixel and the brightest neighboring value in three- and seven-pixel windows. We estimate the mean and variation of these three measurements at each position. The wider windows tolerate small residual motion.

During training a donor profile from another sampled location replaces the original profile. We use donors with lower brightness in the widest window as examples of missing material. The network learns to distinguish these examples from real observations given the expected local appearance and standardized differences. Only healthy images supply both kinds of training examples.

The detector joins pixels scoring above the healthy validation 99.5th percentile. A connected region must exceed the largest sum of excess scores on the validation photographs. We compare the entire region with two narrower outlines. One retains positions brighter than the global median of the reference. The other retains positions brighter than the local eleven-pixel average. We invert the translation before evaluating the outlines.

## Checking for a real loss of brightness

The local outline found all 13 previously missed logical pushpin cases but also flagged three healthy photos at each seed. We tested whether a warning includes stronger evidence than any seen on healthy validation photographs. At each position we take the lowest seven-pixel window maximum observed in training. The deficit is the amount by which a new observation falls below that lower bound, or zero when it is above it.

- The peak check requires a point inside the region where the average deficit in a seven-pixel window exceeds the largest healthy validation average.
- The mass check requires the total deficit in the region to exceed the largest total for an entire healthy validation photograph.

Both checks keep the local outline within a confirmed region. The network still proposes regions. Confirmation does not generate additional ones. The decision to test these safeguards followed inspection of the same benchmark. The results are retrospective.

## Results on pushpins

The peak check alone raised no healthy pushpin alarms but could introduce a wrong warning on a damaged photo. The mass check alone raised one healthy alarm per run. We kept the peak outline when the same photo also passed the mass check. The checks can refer to different regions. We only apply this joint review if all earlier inspections left the photograph clear.

| Inspector | Logical overlap | Logical Dice | Mean logical Dice per defective photo | Structural Dice | Combined Dice | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous, seed 42 | 78/91 | 93.386% | 76.763% | 71.484% | 93.061% | 0/138 |
| Joint review, seed 42 | 91/91 | 93.629% | 87.983% | 71.484% | 93.302% | 0/138 |
| Previous, seed 7 | 78/91 | 93.367% | 76.366% | 71.282% | 93.042% | 0/138 |
| Joint review, seed 7 | 91/91 | 93.613% | 87.635% | 71.282% | 93.285% | 0/138 |

The missing dividers occupy few pixels. Recovering all 13 cases made a much larger difference when each photograph received equal weight. Overlap means at least one correct pixel. It does not imply a complete outline. The two comparisons share the preceding direction checks. These are combined per-photo counts from separate experiments, and the [hybrid benchmark](FIVE_PRODUCT_PROGRESS.md) remains unchanged.

## Does this transfer to other products?

The joint review alone gave these counts on the same 1,568 photographs. Pairs use seeds 42 and 7.

| Product | Logical defects with overlap | Physical defects with overlap | Healthy alarms |
|---|---:|---:|---:|
| Juice bottles | 28 / 30 | 0 / 0 | 0 / 0 |
| Breakfast boxes | 1 / 1 | 2 / 2 | 0 / 0 |
| Screw bags | 0 / 0 | 0 / 0 | 0 / 0 |
| Pushpins | 13 / 13 | 0 / 0 | 0 / 0 |
| Splicing connectors | 5 / 5 | 0 / 0 | 1 / 1 |

A fixed spatial expectation works best for features that consistently occupy the same location. The check recovered no screw bag defects. Pooled logical Dice across five products for this check alone was only 1.93 / 1.88%. It cannot serve as a complete inspector.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/pushpins .artifacts/five/splicing_connectors)
for root in "${roots[@]}"; do python -B -m context_absence_check "$root"; done | cmp - context_absence_results.txt
for root in "${roots[@]}"; do python -B -m context_absence_check "$root" --guard; done | cmp - context_spatial_results.txt
python -B -m context_absence_audit
python -B -m context_absence_guard_audit
python -B -m context_absence_verify .artifacts/five/pushpins
python -B -m unittest tests.test_registered_absence tests.test_context_absence tests.test_context_direction tests.test_context_region
```

Both five-product fits reproduced the initial local-outline counts across 3,136 comparisons. Fresh single-image verification of the joint review matched all 620 pushpin comparisons. These checks cover pixel counts, not mask identity.
