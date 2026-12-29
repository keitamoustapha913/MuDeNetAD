# Shared inventory results through the ragged edge experiment

Each product uses the same discovery procedure with the same options, refitted on its own healthy photos. The procedure selects among specialized models. The networks learn some component properties and relationships, while the selection logic, some shape assumptions and many decisions remain engineered. The same benchmark photos guided development. Independent generalization is unproven.

We pooled pixel counts from separate product evaluations and paired replays. The results below are distinct from the earlier hybrid system. Each pair shows seeds 42 and 7.

| Product | Logical Dice | Structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| [Juice bottle](SITE_MOTION_FOREGROUND.md) | 86.758 / 86.894% | 85.838 / 86.092% | 86.653 / 86.816% | 2 / 0 |
| [Breakfast box](SITE_REGION_DEPTH.md) | 87.018 / 84.110% | 87.499 / 86.533% | 87.127 / 84.668% | 49 / 52 |
| [Screw bag](SITE_RAGGED_EDGE.md) | 89.007 / 90.271% | 84.471 / 85.017% | 88.921 / 90.168% | 2 / 3 |
| [Pushpins](SITE_COLOR_FRINGE.md) | 91.396 / 91.623% | 85.754 / 86.098% | 91.308 / 91.541% | 3 / 3 |
| [Splicing connectors](SITE_EXPANSION.md) | 94.022 / 93.994% | 85.816 / 85.576% | 93.611 / 93.571% | 31 / 32 |
| **All five** | **89.551 / 89.417%** | **86.740 / 86.230%** | **89.285 / 89.119%** | **87 / 90** |

Fourteen of the fifteen product targets passed in both runs. The ragged edge experiment affects only screw bags here. The other four rows retain the preceding evaluation counts. Screw bags cleared 85% structural Dice at seed 7 only. Logical misses affected 19 and 21 of 561 photos, structural misses 87 and 90 of 432, and false alarms 7 and 9 of 575 healthy photos.

## Pixel accounting

For each score divide twice the overlap by predicted area plus annotated area. Add the healthy predicted area once to the denominator. For combined Dice sum both defect groups first. For the all-product row sum pixel counts across products before computing the ratio.

| Product | Seed | Healthy predicted | Logical predicted | Logical annotated | Logical overlap | Structural predicted | Structural annotated | Structural overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Juice bottle | 42 | 1550 | 3057271 | 3291084 | 2754515 | 481596 | 493257 | 419062 |
| Juice bottle | 7 | 2817 | 2839781 | 3291084 | 2664893 | 498583 | 493257 | 428162 |
| Breakfast box | 42 | 0 | 4608324 | 4566898 | 3992034 | 1255158 | 1447627 | 1182454 |
| Breakfast box | 7 | 0 | 4415973 | 4566898 | 3777743 | 1239090 | 1447627 | 1162444 |
| Screw bag | 42 | 1603 | 6431278 | 6974841 | 5966892 | 141159 | 148078 | 122838 |
| Screw bag | 7 | 0 | 7641870 | 6974841 | 6597320 | 143144 | 148078 | 123794 |
| Pushpins | 42 | 97 | 1877908 | 2078659 | 1808110 | 31208 | 32867 | 27515 |
| Pushpins | 7 | 286 | 1886842 | 2078659 | 1816783 | 31448 | 32867 | 27810 |
| Splicing connectors | 42 | 0 | 4614907 | 4550955 | 4308968 | 223529 | 259765 | 207372 |
| Splicing connectors | 7 | 0 | 4610099 | 4550955 | 4305403 | 223954 | 259765 | 206974 |

## Reproduction

Pass the five dataset roots in place of the directory names below. A run with one directory reports that product alone. Each run evaluates both seeds.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.site_inventory_check juice_bottle breakfast_box screw_bag pushpins splicing_connectors \
  --partial --local --unseen --fragment --extra-shape --color-fringe --break-check --site-completion --surface-patch --recolored --unassigned --axis-paths --interior --bare-ends --end-profile --tip-rank --patch-memory --wave-mode wave_conditional --arc-search \
  --radial-scale direct --outline stat --outline-core --ragged-edge --edges --aperture --paired-boundary --color-extent --pair-review --short-extra --opening-review --surface-loss --turn-review --color-choice --arc-texture --dim-span --dim-mask --smooth-span learned --rim-color learned --faint-opening anchored \
  --span-texture --partner direct --link-cells learned --span-residual --expansion \
  --occupancy learned-depth --contrast --spread \
  --foreground --motion-interior --motion-context --motion-frame
```
