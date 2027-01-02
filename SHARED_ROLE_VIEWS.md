# Let healthy inventories choose how to describe an item

Previously the [inventory model](SHARED_ROLES.md) chose its measurements according to how an item was found. Parts in a fixed region always received color and texture measurements. Freely moving parts always received measurements around their centers. Finding an object and deciding which features identify it are different questions.

The [updated inventory model](normal_parts/shared_roles.py) gives both options to every eligible collection. Healthy item counts decide which one to keep. Both runs recovered the previous inventory decisions without using the proposal method to select the measurements.

## What the inspector learns

Imagine seeing many bags with six items. Grouping by size alone can reveal four small objects and two long ones. That grouping misses a bag with three washers and one nut. A useful view should reveal finer distinctions that repeat across healthy bags.

Each proposed item gets a center and scale. The surface view measures average color, fine texture and their variation inside a crop. The radial view measures brightness and its variation at 16 distances from the center, together with the estimated size. We fit a separate neural inventory model to each view.

1. Reward the network for distinguishing individual items while keeping their total assignments consistent between healthy photos.
2. Keep a split only if both groups appear and their counts agree across every complete training and validation set. Repeat inside each accepted group.
3. Choose the view that produced more stable groups. A tie favors the smaller eight-value surface description. During inspection only the selected measurements are computed.

This selection rule assumes that additional repeatable groups are useful. It could reward incidental differences. The feature definitions, item finders, completeness requirements and tie rule are still engineered. No item names, group counts or anomaly annotations enter the selection.

## Why the choice matters

Each pair shows seeds 42 and 7. These are alarms from the inventory check alone, before combining masks. A warning on a logical photo does not establish that its outline was correct.

| Product | View | Learned counts | Logical photos flagged | Healthy photos flagged |
|---|---|---|---:|---:|
| Breakfast box | **Selected surface** | 2, 1 | 17 / 16 | 0 / 0 |
| Breakfast box | Radial | No split | 0 / 0 | 0 / 0 |
| Breakfast box | All measurements together | 2, 1 | 6 / 18 | 0 / 0 |
| Screw bag | Surface | 4, 2 | 0 / 0 | 0 / 0 |
| Screw bag | **Selected radial** | 2, 2, 1, 1 | 46 / 44 | 0 / 0 |
| Screw bag | All measurements together | 2, 2, 1, 1 / 2, 2, 2 | 44 / 15 | 1 / 0 |

Combining every measurement in one network made the second bag run less reliable. The automatically selected view also flagged two structurally damaged boxes and three damaged bags in each run. Those warnings can reflect an item whose changed appearance confused its identity.

## Checks on the learned relationships

We repeated view selection with only the first half of the complete healthy validation sets. The remaining sets were withheld from role validation and view selection. The upstream item search still used the original eligibility checks. We disabled the confidence filter for this diagnostic so it could not hide a count disagreement.

| Healthy sets withheld | Intact sets with inconsistent counts | After shuffling items across photos |
|---|---:|---:|
| 31 breakfast boxes | 0 / 0 | 21 / 13 |
| 17 screw bags | 0 / 0 | 17 / 17 |

Shuffling sometimes preserves the expected inventory by chance. These figures measure count disagreements, not defect recall. Separately, shuffling training items across sets eliminated every accepted split under both views in both runs.

## What changed on real photos?

We repeated the eligibility checks for all five products. Breakfast boxes supplied 351 complete training sets, 62 validation sets and all 275 test photos. Screw bags supplied 236 of 360 training sets, 34 of 60 validation sets and 163 of 341 test photos. The other three products remained ineligible for this inventory check.

The selected inputs matched the earlier float32 measurements for every complete set. Refitting both seeds reproduced the archived inventory warning sizes and pixel overlaps across all 616 box and bag test photos per run. This removes a manual choice while preserving the previous results. It does not improve the reported Dice scores or show that the model can find parts on unfamiliar products. The final downstream pipeline was not retrained in this comparison.

## Reproduction

The [seed 42](shared_role_views_42.txt) and [seed 7](shared_role_views_7.txt) reports list the view, complete training, validation and test counts, learned group sizes, then alarms on healthy, logical and structural photos. Each held row lists the view, withheld set count, intact disagreements and shuffled disagreements. The verification command checks the earlier archived outputs for all three inventory configurations.

```bash
set -eo pipefail
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7; do
  .artifacts/vision/bin/python -B -m normal_parts.shared_role_views_report "$seed" "${roots[@]}" \
    | diff -u "shared_role_views_${seed}.txt" -
  .artifacts/vision/bin/python -B -m normal_parts.shared_roles_report verify "$seed" "${roots[@]}"
done
```
