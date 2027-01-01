# Can healthy parts teach a network which end is missing?

The [length review](CONTEXT_EXTENT.md) chose one direction for an entire pair using a hand-written width rule. On screw bag 030 both observed lengths could fit the shorter role. Extending both in reverse marked 2,774 pixels, including 1,137 correct pixels. The extra warning on the intact neighbor suggested that direction and assignment should be decided together.

## Predicting the missing end

[Direction](context_truncation.py) uses the same candidate scores, alignment and role lengths. From confidently ranked parts near either learned length in healthy training photos, we remove 20% or 40% of the aligned view at either end. Two convolutional classifiers learn which end was removed from the remaining appearance. No real damage masks enter the fit. Inference uses the entire observed candidate and averages predictions across transverse reflections.

For each removal direction the 60 healthy validation images supplied 228 synthetic views. With a zero threshold, seed 42 got 226 and 228 right, and seed 7 got 223 and 228 right. These views share source parts. The raw scores were asymmetric. The positive and negative medians were 12.92 and −5.20 for seed 42 and 12.75 and −4.30 for seed 7. We center each network at the midpoint of its two medians before averaging.

On photo 030 the two average scores were 15.27 and 1.75. Centering reversed the decision for the second candidate alone. When the ends disagree, the review preserves a forward candidate that matches a normal length and extends the reverse candidate. This last choice is an engineered tie-breaker developed after examining this failure. It may suppress a genuine second defect. It does not use a width cutoff to predict direction.

## Comparison

We applied each alternative to empty predictions from the [mixture review](CONTEXT_MIXTURE.md). The reference uses practice assignment 31 and earlier seeds 7 and 7. All rows kept 131/137 logical overlaps, 93.176% pooled logical Dice and zero alarms on 122 healthy photos.

| Direction choice | Physical overlap / 82 | Structural Dice | Mean physical Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Previous width rule | 50 | 58.963% | 39.430% | 92.559% |
| Raw average | 49 | 58.032% | 38.774% | 92.541% |
| Centered average | 50 | 58.864% | 39.362% | 92.556% |
| Centered with intact match preserved | 50 | 59.248% | 39.717% | 92.567% |

On 030 the centered average found 1,070 of 1,459 annotated pixels and marked 2,982 pixels. Preserving the intact match kept those 1,070 hits and reduced the prediction to 1,311 pixels. Compared with the old width rule this sacrifices 67 hits but removes 1,396 false pixels. The improvement comes from this one photo. The eight upstream configurations share it, so they do not supply independent evidence of generalization. Structural localization remains below the 85% goal.

## Reproduction

Run from the root with the vision environment active. The direct check refits the pair and direction models and evaluates all 341 photos. It records scores and pixel counts for 67 candidate photos before the empty-mask restriction. The report checks proposal coverage against the earlier archive and compares all eight sets of fixed earlier predictions. It verifies counts for unanimous directions against existing outlines. Counts alone cannot verify pixel identity.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_truncation_check .artifacts/cross/screw_bag | cmp - context_truncation.txt
python -B -m context_truncation_report
python -B -m unittest tests.test_context_truncation tests.test_context_extent tests.test_context_census
```
