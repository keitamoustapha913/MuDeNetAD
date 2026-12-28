# Shared inventory results through the patch comparison

Each product uses the same discovery procedure with the same options, refitted on its own healthy photos. The procedure selects among specialized models. The networks learn some component properties and relationships, while the selection logic, some shape assumptions and many decisions remain engineered. The same benchmark photos guided development. Independent generalization is unproven.

We pooled pixel counts from separate product evaluations and paired replays. The results below are distinct from the earlier hybrid system. Each pair shows seeds 42 and 7.

| Product | Logical Dice | Structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| [Juice bottle](SITE_MOTION_FOREGROUND.md) | 86.758 / 86.894% | 85.838 / 86.092% | 86.653 / 86.816% | 2 / 0 |
| [Breakfast box](SITE_REGION_DEPTH.md) | 87.018 / 84.110% | 87.499 / 86.533% | 87.127 / 84.668% | 49 / 52 |
| [Screw bag](SITE_PATCH_MEMORY.md) | 88.989 / 90.256% | 75.391 / 76.537% | 88.721 / 89.995% | 8 / 8 |
| [Pushpins](SITE_AXIS_PATHS.md) | 91.396 / 91.623% | 83.829 / 84.491% | 91.277 / 91.515% | 3 / 3 |
| [Splicing connectors](SITE_EXPANSION.md) | 94.022 / 93.994% | 85.816 / 85.576% | 93.611 / 93.571% | 31 / 32 |
| **All five** | **89.545 / 89.412%** | **86.112 / 85.644%** | **89.223 / 89.062%** | **93 / 95** |

Thirteen of the fifteen product targets passed in both runs. The patch comparison affects the mobile inventory route, which only screw bags used here. The other four rows retain the preceding evaluation counts. Both screw bags and pushpins were below 85% structural Dice in both runs. Logical misses affected 19 and 21 of 561 photos, structural misses 93 and 95 of 432, and false alarms 9 and 11 of 575 healthy photos.

## Pixel accounting

For each score divide twice the overlap by predicted area plus annotated area. Add the healthy predicted area once to the denominator. For combined Dice sum both defect groups first. For the all-product row sum pixel counts across products before computing the ratio.

| Product | Seed | Healthy predicted | Logical predicted | Logical annotated | Logical overlap | Structural predicted | Structural annotated | Structural overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Juice bottle | 42 | 1550 | 3057271 | 3291084 | 2754515 | 481596 | 493257 | 419062 |
| Juice bottle | 7 | 2817 | 2839781 | 3291084 | 2664893 | 498583 | 493257 | 428162 |
| Breakfast box | 42 | 0 | 4608324 | 4566898 | 3992034 | 1255158 | 1447627 | 1182454 |
| Breakfast box | 7 | 0 | 4415973 | 4566898 | 3777743 | 1239090 | 1447627 | 1162444 |
| Screw bag | 42 | 4232 | 6431278 | 6974841 | 5966892 | 145353 | 148078 | 112205 |
| Screw bag | 7 | 2488 | 7641870 | 6974841 | 6597320 | 149011 | 148078 | 114643 |
| Pushpins | 42 | 97 | 1877908 | 2078659 | 1808110 | 31324 | 32867 | 26946 |
| Pushpins | 7 | 286 | 1886842 | 2078659 | 1816783 | 31521 | 32867 | 27322 |
| Splicing connectors | 42 | 0 | 4614907 | 4550955 | 4308968 | 223529 | 259765 | 207372 |
| Splicing connectors | 7 | 0 | 4610099 | 4550955 | 4305403 | 223954 | 259765 | 206974 |

## Reproduction

Pass the five dataset roots in place of the directory names below. A run with one directory reports that product alone. Each run evaluates both seeds.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.site_inventory_check juice_bottle breakfast_box screw_bag pushpins splicing_connectors \
  --partial --local --unseen --fragment --extra-shape --break-check --surface-patch --recolored --unassigned --axis-paths --interior --bare-ends --end-profile --patch-memory --arc-search \
  --radial-scale direct --outline stat --edges --color-extent --pair-review --arc-texture --dim-span --smooth-span learned --rim-color learned --faint-opening learned \
  --span-texture --partner direct --link-cells learned --span-residual --expansion \
  --occupancy learned-depth --contrast --spread \
  --foreground --motion-interior --motion-context --motion-frame
```
