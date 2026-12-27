# Which end of the pair is missing material?

All twelve base fits missed the marked area on logical screw-bag photos 094 and 110. Each pair of screw heads nearly touches. The earlier alignment followed the neighboring shaft, so voting among those predictions could never select the correct pixels. An [earlier direction experiment](COMPOSITION.md#learning-which-direction-a-part-extends) had resolved the ambiguity in a different pipeline.

## Learning the correction

On the mobile route we rediscover two landmarks on normal photographs, check that their appearances are complementary and learn the normal lengths. The local direction network compares 120 views around each attachment. A second network measures where each part ends along that direction. We train IntervalNet on the resulting normal pairs, hiding a section of one part or giving it its partner's length. The target is the span whose status changed. The network receives the measured endpoints of both parts and a query position.

We check whether either measured length falls below the short normal range. Two separate training starts must propose an interval and agree on the two sorted lengths within the larger learned tolerance. The first model supplies the mask. For an existing warning, both fits must also find a shortened part whose local direction points into the opposite half-plane from the original texture search and whose length decreased by more than the tolerance. On a previously silent photo we allow a confirmed interval without a reversal. The second model confirms lengths and the reversal decision, not pixel alignment.

In 094, the first model measured 78 and 83 columns using the original orientation. The local estimate turned by 167 degrees and measured 36 and 81. Typical endpoints were 54 and 81. The new warning covered 804 of 887 marked pixels and highlighted 1,075 pixels in total. In 110 it covered 685 of 880 marked pixels with 776 predicted. In 097 only the first main group needed a new warning. It covered 1,491 of 2,174 marked pixels.

## Comparison

| Screw-bag comparison | Logical Dice | Mean logical Dice | Complete logical misses | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| First group before | 96.726% | 85.163% | 3/137 | 86.155% | 96.517% |
| First group after | 96.753% | 86.862% | 0/137 | 86.155% | 96.544% |
| Fresh group before | 96.624% | 85.559% | 2/137 | 85.039% | 96.395% |
| Fresh group after | 96.649% | 86.762% | 0/137 | 85.039% | 96.420% |

The new correction uses starts 42 and 7. A second pair trained at 13 and 31 also produced zero logical misses in each main group. It reached 96.747% and 96.644% logical Dice. Switching which member supplies the mask retained those recoveries. In the 924 overlapping six-fit combinations, both correction pairs improved logical Dice in every combination. In 752 combinations no logical image was completely missed, up from zero combinations. Corrections changed only 094 and 110 across all combinations and 097 in 54 combinations. Structural results and clean alarms were unchanged.

The effect is concentrated in three photos. These combinations reuse twelve fits and the same test images. The comparison uses saved earlier predictions, four refits of the new stage on 360 training and 60 validation photos each, and a replay on 341 screw-bag test photos. It does not retrain the other four products. The design used benchmark feedback. The sampling geometry, routing and arbitration rules remain engineered.

## What contributes to the gain?

On the fresh group with start 42, keeping the original direction in the interval prediction left both complete misses. With the new direction, withholding the second endpoint gave 86.375% mean logical Dice. Including it raised the mean to 86.762%. The older interval rule reached 86.799%. This experiment supports using the local direction and peer information. It does not establish an accuracy advantage over the interval rule.

Replacing every eligible warning at start 42 dropped structural Dice on the first group to 84.831%. Allowing unconfirmed new warnings at start 7 flagged good photo 074 and dropped the fresh group's structural Dice to 84.857%. Two-fit confirmation retained the recoveries and excluded that false alarm.

## Reproduction

Run these commands from the repository root with the archived counts.

```sh
python -m normal_parts.attachment_extent_results
python -m normal_parts.attachment_stability
python -m unittest tests.test_attachment_extent
```

To refit the new stage, set ROOT to the screw-bag dataset and OUT to a temporary directory.

```sh
for seed in 42 7 13 31; do
    python -m normal_parts.attachment_extent_check "$ROOT" "$seed" "$OUT/extent_$seed.xz"
done
python -m normal_parts.attachment_extent_results "$OUT"/extent_{42,7,13,31}.xz
```

The integrated entry point is `normal_parts.attachment_extent.AttachmentInspector`. The two start pairs and their reversed orders are reported separately. The stability script uses the two forward orders.
