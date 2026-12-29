# Shared inventory results through the angular review experiment

Each product uses the same discovery procedure with the same options, refitted on its own healthy photos. The procedure selects among specialized models. The networks learn some component properties and relationships, while the selection logic, some shape assumptions and many decisions remain engineered. The same benchmark photos guided development. Independent generalization is unproven.

We pooled pixel counts from separate product evaluations and paired replays. Fresh end-to-end fits at both seeds matched all 682 [bag](SITE_ARC_REVIEW.md#fresh-runs) and 550 [breakfast box](SITE_DARK_FRACTION.md#fresh-runs) records through the latest inventory stages. The [additional location review](SITE_PALETTE_AGREEMENT.md) is a separate experiment excluded from these totals. The results below are distinct from the earlier hybrid system. Each pair shows seeds 42 and 7.

| Product | Logical Dice | Structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| [Juice bottle](SITE_VARIANT_SPREAD.md) | 86.911 / 87.057% | 85.838 / 86.092% | 86.787 / 86.957% | 2 / 0 |
| [Breakfast box](SITE_DARK_FRACTION.md) | 87.470 / 86.467% | 89.566 / 88.684% | 87.958 / 86.981% | 12 / 14 |
| [Screw bag](SITE_ARC_REVIEW.md) | 94.131 / 94.242% | 86.019 / 86.365% | 93.981 / 94.088% | 2 / 3 |
| [Pushpins](SITE_COLOR_FRINGE.md) | 91.396 / 91.623% | 85.754 / 86.098% | 91.308 / 91.541% | 3 / 3 |
| [Splicing connectors](SITE_WIRE_PROFILE.md) | 94.062 / 94.033% | 88.379 / 87.945% | 93.765 / 93.714% | 0 / 0 |
| **All five** | **91.375 / 91.266%** | **88.373 / 87.865%** | **91.090 / 90.942%** | **19 / 20** |

All fifteen pooled targets passed in both replays. The [thin object](SITE_STROKE.md), [material origin](SITE_ORIGIN.md) and [missing ingredient](SITE_DEPLETION.md) experiments affect only breakfast boxes here. The learned origin check is shown. The [stable range check](SITE_STABLE_RANGE.md) with neural boundary refinement recovered two more damaged boxes in each run. The [fine detail network](SITE_FINE_CHANGE.md) found two cracks in the remaining empty predictions. The [overlay check](SITE_OVERLAY.md) and [neighborhood predictions](SITE_INVENTORY_ZONE.md) recovered seven and eleven further damaged boxes. The [surface reflection check](SITE_SHINE.md) recovered four more per run. The [learned reflection warning](SITE_HIGHLIGHT.md) matched the direct check on all per-photo counts. A direct texture measurement localized the one additional logical defect more accurately. The [span path check](SITE_SPAN_PATH.md), [aligned support check](SITE_ALIGNED_SUPPORT.md) and [part detail network](SITE_PART_DETAIL.md) changed only connectors. The [wire attachment and surface check](SITE_SPAN_DETAIL.md) recovered six more damaged connectors per seed. The [direction check](SITE_REDIRECT.md) recovered four and three logical defects in screw bags. The [occlusion review](SITE_OCCLUSION.md) recovered the last missed logical bag in each run. The [component count range](SITE_MIX_RANGE.md) recovered the last logical breakfast box at seed 7. The [material spread check](SITE_VARIANT_SPREAD.md) located one overfilled bottle at both seeds. The [material reconstruction model](SITE_MATERIAL_RECONSTRUCTION.md) localized two and three additional damaged breakfast boxes. The [texture loss check](SITE_TEXTURE_LOSS.md) located one more foreign object at both seeds. The [surplus type check](SITE_SURPLUS_TYPE.md) improved twelve logical screw bag outlines at both seeds. A [deficit review](SITE_DEFICIT_REVIEW.md) restored one missing-part warning at seed 42. The [accessible area network](SITE_ACCESSIBLE_AREA.md) improved all 48 missing-part outlines per run. The [joint detail check](SITE_JOINT_DETAIL.md) improved two damaged connectors at both seeds and recovered the last complete miss at seed 42. The [socket classifier](SITE_SOCKET_FILL.md) improved seven loose wire outlines per seed. The [wire profile model](SITE_WIRE_PROFILE.md) refined partial outlines along the connecting material. The [moving surface checks](SITE_MOVING_SURFACE.md) recovered four and two damaged breakfast boxes. The [oriented mark detector](SITE_ORIENTED_MARK.md) found one more thin object at both seeds. The [dark fraction check](SITE_DARK_FRACTION.md) located four dark pieces in another box at both seeds. Pushpins retain their preceding counts. The [angular review](SITE_ARC_REVIEW.md) refined seven and six screw bag outlines. Logical misses affected 0 of 561 photos at both seeds, structural misses 19 and 20 of 432, and false alarms 8 and 9 of 575 healthy photos.

## Giving each defective photo equal weight

The following means use the same predicted masks. A complete miss contributes zero. Healthy photos are reported separately. A high pooled score can hide poor performance on small defects.

| Product | Logical mean | Structural mean | Combined mean | Logical misses |
|---|---:|---:|---:|---:|
| Juice bottle | 87.41 / 86.20% | 72.01 / 73.12% | 81.28 / 80.99% | 0 / 0 |
| Breakfast box | 83.59 / 82.39% | 63.65 / 61.34% | 73.21 / 71.44% | 0 / 0 |
| Screw bag | 82.17 / 82.55% | 78.94 / 77.98% | 80.96 / 80.84% | 0 / 0 |
| Pushpins | 85.48 / 86.29% | 78.66 / 79.38% | 82.27 / 83.03% | 0 / 0 |
| Splicing connectors | 84.60 / 84.49% | 75.88 / 74.72% | 80.76 / 80.19% | 0 / 0 |
| **All defective photos** | **84.71 / 84.43%** | **73.59 / 73.08%** | **79.87 / 79.49%** | **0 / 0** |

## Pixel accounting

For each score divide twice the overlap by predicted area plus annotated area. Add the healthy predicted area once to the denominator. For combined Dice sum both defect groups first. For the all-product row sum pixel counts across products before computing the ratio.

| Product | Seed | Healthy predicted | Logical predicted | Logical annotated | Logical overlap | Structural predicted | Structural annotated | Structural overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Juice bottle | 42 | 1550 | 3065911 | 3291084 | 2763148 | 481596 | 493257 | 419062 |
| Juice bottle | 7 | 2817 | 2848693 | 3291084 | 2673768 | 498583 | 493257 | 428162 |
| Breakfast box | 42 | 208 | 4648964 | 4566898 | 4030628 | 1337342 | 1447627 | 1247291 |
| Breakfast box | 7 | 0 | 4625573 | 4566898 | 3974249 | 1321462 | 1447627 | 1227867 |
| Screw bag | 42 | 1603 | 7402058 | 6974841 | 6767339 | 139853 | 148078 | 124527 |
| Screw bag | 7 | 0 | 7540735 | 6974841 | 6839859 | 140591 | 148078 | 124655 |
| Pushpins | 42 | 97 | 1877908 | 2078659 | 1808110 | 31208 | 32867 | 27515 |
| Pushpins | 7 | 286 | 1886842 | 2078659 | 1816783 | 31448 | 32867 | 27810 |
| Splicing connectors | 42 | 0 | 4621460 | 4550955 | 4313875 | 246450 | 259765 | 223695 |
| Splicing connectors | 7 | 0 | 4616644 | 4550955 | 4310292 | 247495 | 259765 | 223056 |

## Reproduction

Pass the five dataset roots in place of the directory names below. A run with one directory reports that product alone. Each run evaluates both seeds.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.site_inventory_check juice_bottle breakfast_box screw_bag pushpins splicing_connectors \
  --partial --local --unseen --fragment --extra-shape --color-fringe --break-check --site-completion --surface-patch --recolored --unassigned --axis-paths --interior --bare-ends --end-profile --tip-rank --patch-memory --wave-mode wave_conditional --arc-search --arc-review neural \
  --radial-scale direct --outline stat --outline-core --ragged-edge --edges --aperture --paired-boundary --color-extent --color-reach --pair-review --short-extra --opening-review --surface-loss --turn-review --redirect --occlusion --surplus-type --deficit-review --accessible-area learned --color-choice --arc-texture --dim-span --dim-mask --smooth-span learned --rim-color learned --faint-opening anchored \
  --span-texture --partner direct --link-cells learned --span-residual --span-path both --aligned-support --part-detail joint --span-detail --contact --wire-profile fused --expansion \
  --occupancy learned-depth --contrast --spread --scuff --stroke --origin learned --depletion learned --stable-range learned --fine-change --overlay --zone --shine learned --mix-range --variant-spread --material-reconstruction --texture-loss learned --moving-surface --oriented-mark --dark-fraction learned \
  --foreground --motion-interior --motion-context --motion-frame
```

## Checking the counts and sensitivity

To check the archived results, run the following command with paths to the five original collections.

```sh
python -m normal_parts.site_inventory_audit juice_bottle breakfast_box screw_bag pushpins splicing_connectors
```

For a fresh comparison add `--counts-dir output` to the inventory command and then to the audit command. Choose a directory without existing product CSVs. The evaluator writes each product's per-photo counts after both seeds finish.

The audit matched the photo IDs and annotated pixel areas against all 1,568 original photos for each seed. It checked the intersection and union bounds and recomputed Dice, complete misses and healthy alarms from the 3,136 records. Counts alone cannot reconstruct the predicted masks or independently verify the locations of the intersections.

At the dark fraction checkpoint, removing one photo at a time kept 14 of the 15 pooled product scores above target in every comparison at each seed. Screw bag structural Dice fell to 84.046% and 84.532% without photo 061. Fourteen single omissions at seed 42 and two at seed 7 reduced that score to 85% or below. This sensitivity check uses the same predictions without retraining.

After the angular review, the same audit passed all 15 pooled targets at both seeds under every single-photo omission. The lowest structural scores for bags were 85.062% and 85.436%. This checks the influence of individual examples. It does not show how the detector performs on a new collection.
