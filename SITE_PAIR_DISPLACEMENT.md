# Is one part missing or is the whole pair out of place?

The [attachment experiment](SITE_ATTACHMENT_OFFSETS.md) could identify mismatched connections. Some images still received a small warning even when the entire assembly was missing or displaced. Conversely a missing end sometimes produced a warning across most of the photo.

## Learning from normal pairs

The [new comparison](normal_parts/site_pair_displacement.py) reuses the axis and gap discovered from normal photos. It requires the strongest foreground column in the gap to be weaker than the weakest side peak across all healthy training and validation examples. Only connectors qualified. No product names or supplied coordinates enter the model.

We use the peak and total foreground in each of three regions. The classifier learns from intact profiles and artificial edits of healthy training profiles. We clip a single end to the strength of the intervening material, erase the entire profile or move an end into the center by translating the profile. We include partial damage and extra central material as examples where the pair may still be present. Without these last examples the prototype mistook physical damage for global displacement.

A missing side receives the typical foreground of healthy examples with a similar surviving partner size. For an absent or displaced assembly we mark the whole image. This choice reflects the benchmark annotations and was made after examining failures. The classifier learns the type of violation. The outline rules remain manually designed.

A separate review removes a large warning only when the predicted area exceeds the largest healthy foreground area, both relationship checks are silent, all six measurements are in range and confidence in the intact class is at least the healthy minimum. This rule could hide genuine defects outside this benchmark. The decision uses predicted area and healthy statistics only.

## Connector results

All scores are Dice percentages, with seeds 42 and 7 shown in order.

| Policy | Logical | Structural | Combined | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 64.678 / 63.801 | 18.774 / 20.646 | 62.131 / 60.323 | 12 / 7 |
| Direct peak and area checks | 81.562 / 84.662 | 18.774 / 20.646 | 78.037 / 79.923 | 12 / 7 |
| Neural classifier | 81.562 / 84.662 | 18.774 / 20.646 | 78.037 / 79.923 | 12 / 7 |
| Neural classifier with review | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 | 3 / 1 |

The direct and learned alternatives produced identical pixel counts per image. The review removed nine and six healthy alarms. This accounts for the increase in pooled structural Dice. Overlap on damaged products stayed at 30 / 28 of 85.

Fourteen logical connector cases have full-image annotations. On these, the new masks recovered 1,017,645 / 1,267,220 additional correct pixels. On twelve other cases the predicted area shrank by 239,055 / 165,465 pixels while correct overlap changed by +1,771 / −649 pixels. Only one more logical image had any correct overlap in each run. Mean logical Dice per connector rose from 47.583 / 48.164% to 53.641 / 54.298%. The pooled gain overstates the improvement on a typical image.

## Reproduction

The command below runs all stages. The last column includes review.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --pairs .artifacts/five/splicing_connectors ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/pushpins
```

We evaluated the new stage on all five sets of in-memory image grids and combined it with the previous per-photo counts. A fresh end-to-end run on the only qualifying product, splicing connectors, reproduced the reported scores and overlap counts for every policy at both seeds.
