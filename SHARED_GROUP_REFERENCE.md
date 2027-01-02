# Can one healthy photo explain a whole group?

Imagine an orange drink with a banana label. The liquid matches one healthy bottle and the picture matches another. If we let every square choose its own example, the combination can pass. We tested whether requiring related squares to match the **same** healthy example would expose such combinations.

The [previous experiment](SHARED_PREDICTIVE_GROUPS.md) learned which squares change together. Predicting a square from its peers can fail when they all change together. Here we also compare the group with a library of healthy appearances. Each group can pick its own reference. The groups are tied to locations and may span several objects.

## What changed on real photos?

The group comparison improved logical Dice on connectors from 4.475% to 35.450 / 35.879%. It touched 14 / 15 of 108 logical defects, up from five, while flagging five healthy connectors instead of one. Breakfast box structural Dice rose from 7.643% to 35.370 / 31.345%. Bottle logical Dice fell from 41.595% to 31.412 / 35.223%.

Each pair shows seeds 42 and 7. A hit requires at least one correct pixel. The final column gives equal weight to the five products' pooled combined Dice scores.

| Standalone comparison | Logical hits of 561 | Physical hits of 432 | Healthy alarms of 575 | Mean combined Dice |
|---|---:|---:|---:|---:|
| Independent patches | 134 / 134 | 27 / 27 | 6 / 6 | 17.96 / 17.96% |
| Shared reference per learned group | 122 / 129 | 33 / 44 | 20 / 15 | 20.74 / 21.54% |
| Network using local comparisons | 105 / 112 | 10 / 11 | 7 / 8 | 20.27 / 20.81% |
| Network with fixed square groups | 121 / 115 | 20 / 25 | 6 / 3 | 20.56 / 18.69% |
| Network with learned groups | 85 / 91 | 6 / 9 | 9 / 9 | 16.06 / 14.90% |

**We kept the main inspector unchanged.** Sharing a reference raised average combined Dice but lost logical hits and increased false alarms. Learning how to mix the comparisons performed worse than using fixed squares in both runs. The scores do not establish that the groups identify meaningful parts. In particular, fixed locations give little information about the identity or number of loose screws. A useful next test would compare matches before and after following individual objects as they move.

## How to repeat the comparison

We use the first 96 healthy training photos by filename for each product. The [group model](normal_parts/shared_predictive_groups.py) learns 36 soft groups on a 24 by 24 grid. We measure squared differences at each location against each healthy reference. The patch check takes the minimum first. The joint check averages differences within each group before choosing a reference, then sends the group's score back to its members in proportion to membership.

For each product we train the scoring networks using only the other four products. The target still supplies its own healthy references, groups and calibration photos. Each training photo supplies one synthetic example. We shift the appearance of a rectangle or learned group, or copy that area from a different healthy photo. All networks see the same edits. The source photo is excluded from reference matching during training. We balance edited and unedited cells in each batch.

The local network sees deviation from the usual appearance and the nearest patch distance. The other networks also see peer prediction error, distance to the strongest group's chosen reference at this cell, joint distance and distance between group averages. Each input is divided by its location's healthy training 99th percentile with a floor of 0.001. The networks see log-transformed values and neighborhood averages over three and seven cells per side.

We sum positive log ratios for touching patches or positive network logits capped at 20. Only regions stronger than every healthy validation region trigger a warning. We resize masks by nearest neighbor. The benchmark has guided development, so this is a retrospective test.

Run from the repository root with the five unpacked dataset directories in this order.

```bash
for seed in 42 7
do
  python -m normal_parts.shared_group_reference_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

[Seed 42](shared_group_reference_42.txt) and [seed 7](shared_group_reference_7.txt) list seed, product, comparison, logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Each separate Dice calculation includes the healthy photos. Combined Dice counts them once.
