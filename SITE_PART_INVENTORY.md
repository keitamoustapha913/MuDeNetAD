# Can the network learn the usual mix of items inside a region?

The [previous standalone pipeline](SITE_VARIANT_TEMPLATES.md) detected missing materials but could overlook a compartment full of the wrong fruit. Its breakfast-box logical Dice was 72.86% and 73.54%. This experiment asks whether a consistent mix of objects can be learned from healthy photos without fruit labels or fixed coordinates.

## Learning from normal photos

The [inventory check](normal_parts/site_part_inventory.py) runs after [patch location](SITE_PATCH_LOCATION.md) discovers a repeatable subdivision. It fills holes in the foreground mask and measures the largest distances from interior points to the background. In each region it retains peaks whose median radius exceeds half the strongest median. Only one breakfast-box region qualified with multiple peaks. It suggested three items and a radius of 29 pixels on the 256 by 192 grid.

Peaks alone were unreliable when items touched. Instead, changes in brightness around a ring vote for the center of each item. A small neural network reads color percentiles and channel ratios inside each detected circle. It learns to assign each item to one of two types. The training loss rewards confident assignments, use of both types and a stable total for each type across healthy photos. The item order can change freely.

The network learned a typical two-to-one split. The rounded count matched that split in 55 of 62 healthy validation boxes at each seed. We require at least 85% agreement and flag only soft counts outside the entire training and validation range. If a different compartment already has a warning, we keep that prediction. Otherwise the new warning covers locations inside estimated item circles in more than 5% of healthy training images.

## What changed?

Pairs show seeds 42 and 7. The group discovery is shared. These are logical localization results.

| Breakfast-box prediction | Pooled Dice (%) | Mean per defective photo (%) | Overlap / 83 | Healthy alarms / 102 |
|---|---:|---:|---:|---:|
| Previous patch location | 72.863 / 73.536 | 66.576 / 66.917 | 72 / 72 | 0 / 0 |
| Add learned inventory with previous region outline | 79.046 / 79.725 | 74.818 / 75.159 | 80 / 80 | 0 / 0 |
| Use the learned extent of item movement | 80.700 / 81.383 | 75.985 / 76.326 | 80 / 80 | 0 / 0 |

Twelve masks changed per run. Eight previously missed defects gained overlap and no earlier overlap was lost. Three defects still had no overlap in each run. Raising the coverage cutoff to 10% gave 80.523 / 81.208% pooled Dice and 20% gave 80.049 / 80.734%. Removing any one box from scoring left at least 80.152 / 80.856% with the selected outline.

| Product | Pooled logical Dice (%) | Overlap | Healthy alarms |
|---|---:|---:|---:|
| Juice bottle | 83.065 / 83.065 | 124 / 124 of 142 | 0 / 0 |
| Breakfast box | 80.700 / 81.383 | 80 / 80 of 83 | 0 / 0 |
| Screw bag | 81.116 / 80.405 | 132 / 130 of 137 | 10 / 14 |
| Pushpins | 91.545 / 91.168 | 78 / 78 of 91 | 0 / 0 |
| Splicing connectors | 87.389 / 87.395 | 86 / 86 of 108 | 0 / 0 |
| **All five** | **83.502 / 83.418** | **500 / 498 of 561** | **10 / 14 of 575** |

We reloaded the four collections reaching the patch location check using existing discovered groups. Only breakfast boxes qualified. The 185 box pixel-count rows matched the prototype in both runs. We reused unchanged predictions for the other products, including bottles handled earlier by variant templates. Reference areas matched the previous evaluation on all 1,136 photos. Total predicted, reference and overlapping pixels were 21,180,795 / 21,462,437 / 17,803,947 at seed 42 and 20,967,553 / 21,462,437 / 17,697,187 at seed 7.

All five pooled logical scores now exceed 80%, but mean Dice per defective photo is 68.172 / 68.295%. The method assumes roughly circular items with brighter surroundings and tests a binary split. It may highlight the entire compartment for one wrong item. The outline cutoff and feature choices benefited from test feedback. These retrospective results do not establish blind generalization. Structural and combined localization remain untested in this standalone pipeline.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --part-inventory "${roots[@]}"
python -m unittest discover -s tests -p test_site_part_inventory.py
```

The option includes variant templates and earlier fallbacks. For patch location the third and sixth columns include the inventory review. Omitting the option preserves previous experiments.
