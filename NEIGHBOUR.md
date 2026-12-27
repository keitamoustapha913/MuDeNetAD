# Which screw does this end belong to?

After [checking for missing inventory](SHORTFALL.md), the second run scored 80.0021% mean logical Dice on bags. The pooled result was already above 93%. We inspected the remaining complete misses because a small missing section can have little influence on the pooled number.

## Why the direction was wrong

The [paired length model](MOBILE_EXTENT.md) learns two landmarks, an appearance template for a part extending from each landmark and an endpoint predictor. When two screw heads touch, both can contribute to one candidate direction. In logical photo 093 the first run followed the second head and estimated lengths of 1 and 54 in the sampled strips. It had too little evidence to attempt a repair.

We now exclude directions whose forward centreline passes within the detected radius of the other landmark. We use the existing template sampling grid and learned landmark positions. The highest remaining template response supplies a new view for the same neural length and relationship models. On 093 they estimated 37 and 54. The new warning covered 1,707 of the 2,252 marked pixels in run A and 1,770 in run B.

Looking behind the landmark as well excluded a valid direction on 110. Restricting the check to the forward part of the template recovered that defect. Halving or increasing the forward exclusion radius by 50% produced the same retained logical scores on this benchmark.

## Two other ways the landmarks can interfere

- On 006 and 016 in run B, another head extended the apparent shaft past the longest learned endpoint. When that happens, we replace samples around the other head with the median intensity of the two strips and estimate the lengths again. On 006 the estimate changed from 81 and 93 to 81 and 78. Two individually plausible long parts violate the learned length pairing.
- On 023 in run A, a third candidate exceeded the normal spare limit. Pairing it with the strongest landmark produced weak directional support. We allow the original pair when its support is normal, a separate contrast check confirms the violation and none of three rotated views accepts the pair.

These two checks only fill empty predictions. A direction correction can also replace a warning of equal or smaller area. This safeguard preserved the larger damage warning on physical bag 054. The comparison uses areas alone. It cannot establish that the replacement covers the same pixels.

## Comparison on 137 logical bags

| Stage | Mean logical Dice A / B | Complete misses A / B |
|---|---:|---:|
| Previous | 81.26% / 80.0021% | 5 / 8 |
| Reject directions crossing the other head in either direction | 83.49% / 82.94% | 2 / 3 |
| Forward check alone | 84.10% / 83.55% | 1 / 2 |
| Forward check plus endpoint and spare checks | **84.70% / 84.68%** | **0 / 0** |

The retained correction changed seven and eight logical photos. It preserved the predictions on all 82 damaged bags and all 122 good bags. The two main models made no proposals on the 60 good validation photos. A second inference pass on the 15 changed cases reproduced the predicted areas and intersections using prior areas and freshly loaded annotations. Even one correctly marked pixel counts as overlap, so zero complete misses does not imply perfect outlines.

## What happens if we retrain the correction?

We froze both previous baselines and separately refitted the landmark, direction and length models on the same good training images with two additional seeds.

| Baseline | New training seed | Mean logical Dice on bags | Complete logical misses |
|---|---:|---:|---:|
| A | 13 | 84.71% | 0 |
| A | 31 | 84.18% | 1 |
| B | 13 | 84.02% | 1 |
| B | 31 | 84.70% | 0 |

All four comparisons improved mean logical Dice over the respective baseline. The zero-miss result did not repeat every time. These are retraining checks on a benchmark that informed the design. Only the screw-bag collection qualified for the earlier paired mobile detector. Other products retain their previous predictions. The two-part assumption, direction exclusion, median replacement and selection rules remain engineered.

## Reproduction

Run in the vision environment. The two results commands without a directory replay archived counts. The main comparison verifies the length model's calibration summary against the previous fit. Fresh fits can have different calibration summaries.

```bash
out=$(mktemp -d)
for seed in 42 7 13 31
do
  python -m normal_parts.neighbour_check .artifacts/cross/screw_bag "$out" "$seed"
done
python -m normal_parts.neighbour_results "$out"
python -m normal_parts.neighbour_repeat "$out"
python -m normal_parts.five_product_audit
python -m unittest tests.test_neighbour tests.test_mobile_extent
```
