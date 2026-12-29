# Can distant relationships transfer to an unseen collection?

A patch can be ordinary for its location and incompatible with the rest of the product. The earlier [attention experiment](SITE_ATTENTION.md) found that nearby cells dominated reference selection. This experiment excludes the surrounding five by five cells and tests whether one scoring rule can use more distant relationships. It is a standalone detector. It receives no predictions from the inventory model.

## What is learned

The [pair model](normal_parts/site_distant_swap.py) describes each of 16 by 16 cells by six color means and standard deviations. All but the last 72 sorted healthy training photos of each collection provide position means, regularized whitening transforms and cross-covariances. Each cell selects eight distant partners by the sum of squared cross-covariances. The leading left and right singular vectors of each selected block give two measurements that tend to rise and fall together.

The network compares these measurements, their disagreement, their signs, the fitted association and the local distance from normal. It scores the eight pairs with shared weights and combines the mean and maximum of their learned features. No product name or component coordinates enter the network. A grid cell can cover several parts or only part of one object. These associations may reflect lighting and camera motion.

For each of five rotations, the neural optimizer sees examples from four collections only. The fifth supplies its own healthy reference statistics and validation thresholds. We use 72 other healthy training photos per source and eight random draws. Each draw copies a four by four block of descriptors from a different photo. Working with descriptors prevents a seam in the image from changing the appearance of an individual cell.

- **Paired** ranks each copied cell above that exact cell in its original donor photo. The local input is identical in each pair.
- **Spatial** adds a comparison against a randomly selected untouched cell in the same edited photograph. A ranking loss on a fixed query alone does not constrain how score levels compare between locations.
- **Mixed** retains the spatial loss and draws a new source position for half the blocks. Source and destination can coincide. Some edits are visually interchangeable.

We evaluated the same 575 test swaps at corresponding locations in all three experiments. The first control uses only local whitened distance. The second averages the log of one plus the absolute difference along paired directions scaled by their expected disagreement.

## What each objective improved

Each pair of numbers shows neural training seeds 42 and 7. The first column measures how often a copied cell scores higher than the same patch in the donor, with half credit for ties. Recall measures the fraction of marked area inside the top 26 cells, splitting tied ranks. Each photo has equal weight. The real annotations cover 561 logical cases.

| Method | Paired wins | Synthetic recall | Real logical recall |
|---|---:|---:|---:|
| Local distance | 50.00% | 14.48% | 39.20% |
| Pair disagreement | 68.32% | 30.89% | 31.27% |
| Paired | 69.18 / 69.33% | 30.74 / 29.12% | 22.19 / 27.94% |
| Spatial | 68.73 / 68.77% | 32.96 / 32.61% | 27.49 / 28.86% |
| Mixed | 69.50 / 68.59% | 31.27 / 30.47% | 39.01 / 39.40% |

Adding spatial comparisons improved synthetic localization at both seeds. Adding different source positions then improved real recall in both runs while reducing synthetic recall. Mixed training roughly matched the local control across products. This limits what the synthetic result establishes.

| Real logical recall | Local distance | Mixed 42 / 7 |
|---|---:|---:|
| Juice bottle | 61.07% | 63.81 / 64.21% |
| Breakfast box | 36.38% | 38.50 / 38.10% |
| Screw bag | 27.47% | 24.27 / 25.62% |
| Splicing connectors | 34.76% | 29.39 / 30.28% |
| Pushpins | 30.59% | 34.37 / 33.44% |

The transferred rule improved fixed-area recall on bottles, boxes and pushpins at both seeds. It lost recall on bags and connectors. We inspected benchmark results during design. The product holdout applies to the neural training examples. This is not a blind benchmark.

## Reproduction

Use the vision environment and thread settings from the [inventory evaluation](SITE_INVENTORY_TOTALS.md#reproduction). Keep root order fixed because source batches are drawn in rotation.

```bash
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/splicing_connectors .artifacts/five/pushpins)
python -m normal_parts.site_distant_swap_check "${roots[@]}"
python -m normal_parts.site_distant_swap_check --spatial "${roots[@]}"
python -m normal_parts.site_distant_swap_check --spatial --relocate "${roots[@]}"
python -m normal_parts.site_distant_swap_dice "${roots[@]}"
```

The check prints the local control, pair disagreement and the two trained networks. Its hit counts operate on coarse cells. The Dice command evaluates the full projected masks. It prints pooled Dice, mean Dice, overlapping logical photos and healthy alarms in the order local, disagreement, paired 42 and 7, spatial 42 and 7, mixed 42 and 7.

## Standalone logical Dice

For each product and method we set a single threshold to the highest cell score on healthy validation images. Each cell exceeding it becomes a full rectangular warning at evaluation resolution using nearest-neighbor resizing. Pooled Dice includes false positive pixels on healthy photos. The mean gives each logical photo equal weight. The test included 561 logical cases and 575 healthy photos.

| Method | Pooled Dice | Mean Dice | Logical photos touched | Healthy alarms |
|---|---:|---:|---:|---:|
| Local distance | 13.77% | 7.00% | 98 | 11 |
| Pair disagreement | 9.48% | 8.43% | 141 | 13 |
| Paired | 2.12 / 9.75% | 3.10 / 8.18% | 91 / 134 | 4 / 6 |
| Spatial | 1.43 / 1.60% | 2.16 / 2.02% | 77 / 62 | 9 / 8 |
| Mixed | 14.74 / 14.97% | 9.23 / 9.90% | 142 / 145 | 13 / 11 |

| Product | Mixed pooled Dice, 42 / 7 | Logical photos touched, 42 / 7 |
|---|---:|---:|
| Juice bottle | 19.98 / 22.69% | 88 / 93 of 142 |
| Breakfast box | 44.52 / 43.89% | 40 / 40 of 83 |
| Screw bag | 0.07 / 0.01% | 4 / 1 of 137 |
| Splicing connectors | 0.42 / 0.26% | 7 / 6 of 108 |
| Pushpins | 0.10 / 0.21% | 3 / 5 of 91 |

Mixed training improved both aggregate Dice measures over the two controls in both runs. It is far below the 80% target. The gap between fixed-area recall and thresholded overlap is especially large for pushpins. Only three and five images had any overlap after thresholding. The next comparison needs to separate failures of calibration from failures of the underlying relationships. This standalone result does not change the inventory predictions.
