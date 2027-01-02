# Learning where moving parts belong

A tray can contain the right number of pins while two occupy the same space and another space is empty. The [previous appearance detector](SHARED_FIELD_CHANNELS.md) found part of 13 of 91 logical pushpin defects in each run. An earlier [compartment model](SHARED_CELLS.md) used the bright lines of a regular grid. This experiment asks whether we can infer the spaces from where the objects move, without detecting dividers or specifying a grid.

## Finding repeated sites from healthy photos

1. Measure the difference between the strongest and weakest color channels at each pixel. Learn a cutoff using Otsu's method on the first 96 healthy training photos. Group connected pixels above the cutoff and discard groups smaller than 10 pixels or 35% of the largest group at half resolution.
2. Count the remaining groups. Look for a recurring count of at least two in at least 80% of both training and healthy validation photos. No product name or expected number of parts enters this test.
3. For each training photo with the expected number, match the detected centers one to one with the current site centers. Update the centers and repeat. This allows the order in which the objects were detected to change across photos.
4. Give every pixel of a matched object its estimated site identity. A small neural network learns to predict that identity from the two normalized coordinates. The loss is cross-entropy against the automatically assigned identities. A control assigns every pixel to its nearest center.
5. Learn the median amount of colored material per site. Compare each site with half to one and a half times its median, widening the limits to include observed training and validation extremes. Reject the model when fewer than 80% of either set have ordinary amounts everywhere before widening. Mark an underfilled site in full. For an overfilled site, mark the colored material and a one-pixel margin.

The [site model](normal_parts/shared_mobile_sites.py) learns boundaries from occupied pixels. Regions where no object ever appeared are extrapolations. The color measure, size rules, assignment procedure and warning rules remain hand-designed.

| Product | Most frequent group count | Training matches of 96 | Validation matches | Count accepted |
|---|---:|---:|---:|---|
| Juice bottle | 1 | 86 | 53 / 54 | No |
| Breakfast box | 2 | 90 | 53 / 62 | Yes |
| Screw bag | 3 | 34 | 13 / 60 | No |
| Pushpins | 15 | 96 | 69 / 69 | Yes |
| Splicing connectors | 1 | 68 | 40 / 60 | No |

These are colored groups, which need not correspond to individual parts. In particular, two breakfast box groups cannot establish the number of food items.

## Does the assignment matter?

For pushpins, nearest-center assignment gave ordinary amounts in 95 of 96 training photos and 68 of 69 validation photos. Neural assignment reached 96 and 69 in both runs. The following comparisons use seeds 42 and 7 on the same test photos. Hits require at least one correctly highlighted pixel.

| Pushpin method | Logical Dice | Mean logical Dice per photo | Logical hits | Healthy alarms of 138 |
|---|---:|---:|---:|---:|
| Prior appearance detector | 0.865 / 0.851% | 6.711 / 6.645% | 13 / 13 | 3 / 3 |
| Total count alone | 32.493 / 32.493% | 23.190 / 23.190% | 66 / 66 | 0 / 0 |
| Nearest center alone | 82.853 / 82.853% | 69.288 / 69.288% | 78 / 78 | 4 / 4 |
| Neural sites alone | 85.413 / 85.291% | 71.629 / 71.535% | 78 / 78 | 0 / 0 |
| Neural sites, then appearance | 85.226 / 85.101% | 78.340 / 78.180% | 91 / 91 | 3 / 3 |

The count control highlights the entire image for a shortage and all colored material for a surplus. Its outlines are deliberately coarse. Among 25 logical photos with exactly 15 detected groups, counting found none, site assignment found 12 and the appearance detector found the other 13. This subgroup uses detected counts, not human verification of inventory. Both assignment methods found the same number of defects. The neural advantage came from better outlines and fewer healthy alarms.

All 91 combined hits do not mean 91 perfect outlines. Only 60 / 62 photos exceeded 80% Dice individually. Adding appearance to neural sites improved mean logical Dice while slightly reducing pooled logical Dice.

### Rotation control

We rotated the training and validation measurements by a quarter turn, retrained and rotated the predicted partitions back. After matching arbitrary site identities, mean intersection over union was 93.730 / 91.480% for pushpins and 99.612 / 99.258% for breakfast boxes. Nearest centers reached 100% in both cases. This tests how the partitions follow the observations, without claiming rotation invariance of the full detector.

## Integrating the earlier inventory and appearance models

The [mobile inventory check](normal_parts/shared_free_inventory.py) repeats the healthy count and identity tests from the [previous moving part experiments](SHARED_PART_MIX.md). Only screw bags passed both tests. The learned mix matched all 96 training bags and 58 / 59 of 60 validation bags. For this branch we reused the verified [material predictions](SHARED_RESIDUAL_MATERIAL.md), rebuilt the [outline correction](SHARED_SILHOUETTE_COMPLETION.md) and reapplied the [plain texture check](SHARED_TEXTURE_CONSISTENCY.md). This branch already achieved the reported screw bag scores. The new contribution there is its integration with the five-product procedure.

The selected rule uses the free inventory alone when that check passes. Otherwise it gives the neural site warning priority if every training and validation photo has the same detected count. When the count varies, the appearance warning has priority. The lower-priority method can warn on a silent photo. We chose this rule after seeing breakfast box failures. Its inputs are healthy statistics, but the development benchmark influenced the rule.

| Five-product comparison | Logical hits of 561 | Physical hits of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Appearance only | 134 / 133 | 68 / 69 | 5 / 5 |
| Appearance first, then inventories | 325 / 324 | 96 / 97 | 6 / 5 |
| Inventories first, then appearance | 327 / 326 | 102 / 103 | 6 / 5 |
| Selected rule | 326 / 326 | 101 / 101 | 4 / 3 |

Inventory priority on breakfast boxes lowered logical Dice to 52.273 / 52.205% without increasing the number of logical hits. The selected rule retained the prior appearance scores there. On bags, keeping the mobile branch alone sacrificed one / two physical hits compared with inventory first, while avoiding two extra healthy alarms per seed.

| Product | Selected logical Dice | Structural Dice | Combined Dice | Logical hits | Physical hits |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 24.347 / 25.539% | 16.191 / 16.056% | 23.300 / 24.329% | 75 / 76 | 17 / 17 |
| Breakfast box | 58.294 / 57.988% | 24.655 / 21.998% | 51.768 / 51.041% | 40 / 40 | 16 / 13 |
| Screw bag | 90.698 / 89.669% | 55.673 / 56.460% | 90.111 / 89.078% | 116 / 115 | 35 / 37 |
| Pushpins | 85.226 / 85.101% | 20.836 / 24.080% | 83.578 / 83.725% | 91 / 91 | 29 / 29 |
| Splicing connectors | 3.043 / 3.046% | 7.744 / 9.128% | 3.322 / 3.413% | 4 / 4 | 4 / 5 |

This standalone experiment clears four of the 15 pooled targets per run. It remains separate from the [main shared inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results). The two seeds found the same 315 logical and 95 physical defects. The most severe logical gap is connectors. Only four of 108 were touched in either run. Connected colored regions can merge several distinct parts into one, making component identity and relationships inaccessible to this count check.

## Reproduction

First build the [material cache](SHARED_SILHOUETTE_COMPLETION.md#reproduction) and [appearance masks](SHARED_FIELD_CHANNELS.md#reproduction). Then run from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/pushpins .artifacts/five/splicing_connectors)
python -B -m normal_parts.shared_free_inventory .artifacts/outline.npz .artifacts/mobile_inventory "${roots[@]}"
python -B -m normal_parts.shared_mobile_sites_report verify .artifacts/channel_masks .artifacts/mobile_inventory "${roots[@]}"
```

The [report](shared_mobile_sites_results.txt) checks prior appearance and active mobile scores. Method rows show product, seed, method, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice per damaged photo. The logical detail rows show mean logical Dice and counts exceeding 50% and 80% per photo. Rotation rows show mean and minimum site overlap. Stability rows count hits in both runs, only seed 42, only seed 7 and neither. Healthy rows count alarms instead of hits.
