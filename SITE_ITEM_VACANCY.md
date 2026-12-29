# Which part of the compartment is empty?

The [previous detector](SITE_CELL_BOUNDARIES.md) highlighted an entire compartment in six breakfast boxes with some fruit missing. In photo 059 the warning covered 74,624 pixels. The annotation covered 18,380. We wanted to predict the space normally occupied by the missing item, even when it left no visible outline.

## Learning from healthy examples

The [vacancy review](normal_parts/site_item_vacancy.py) uses the existing inventory detector to estimate the size and number of recurring items. It found three positions. For each healthy photo we order the item centers along the longer axis of the compartment and assign each foreground pixel to its nearest center. A small network learns to predict that assignment from pixel coordinates across photos. This gives us a map of where each item usually appears.

We keep locations covered by the estimated item disks in more than 5% of healthy training images. We tried several coverage cutoffs during development. For each position we measure the fraction of foreground in healthy training and validation photos. A position is unusually empty when it falls below the lowest healthy value.

The review only replaces a prediction that exactly matches a whole compartment. It abstains if any position has zero minimum healthy coverage, if it cannot recover all positions, or if all or none appear empty. The network learns the outlines. The ordering, foreground measurement and decision rules remain hand-designed.

## Where did the gain come from?

Mean Dice on the same six logical photos (058, 059, 060, 061, 062 and 069) was as follows.

| Outline | Seed 42 | Seed 7 |
|---|---:|---:|
| Whole compartment | 50.10% | 50.10% |
| Assign each pixel to the nearest median center | 87.57% | 87.57% |
| Learned assignment | 88.92% | 89.61% |

The simple comparison used the same support and coverage calculation. Separating the positions accounted for most of the improvement. The learned assignment improved every one of these six examples over the median centers at both seeds. These were known development cases. Six examples cannot establish that the learned method will outperform the simpler rule on new products.

## Breakfast box results

Pairs show seeds 42 and 7. These are improvements to existing warnings. The number of logical cases with any overlap stayed at 80 of 83.

| Dice (%) | Before | After |
|---|---:|---:|
| Pooled logical | 85.783 / 86.828 | 88.265 / 89.391 |
| Mean logical per defective photo | 81.212 / 81.750 | 84.018 / 84.607 |
| Pooled structural | 87.945 / 86.662 | 87.945 / 86.662 |
| Pooled combined | 86.274 / 86.790 | 88.191 / 88.749 |
| Mean combined per defective photo | 63.724 / 62.641 | 65.071 / 64.011 |

## Five-product replay
We refitted the regional detector on the breakfast box images and compared pixel counts for all 275 photos at both seeds. Only the six listed rows changed. We substituted those rows into the previous five-product evaluation and checked that all 1,568 reference areas stayed identical. The other four products bypass this branch. These totals use recorded counts for unchanged predictions.

| Dice (%) | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical | 89.830 | 89.773 |
| Pooled structural | 87.299 | 86.433 |
| Pooled combined | 89.578 | 89.437 |
| Mean logical per defective photo | 81.002 | 80.957 |
| Mean structural per damaged photo | 65.641 | 64.858 |
| Mean combined per defective photo | 74.320 | 73.953 |

All 15 pooled targets still pass at both seeds. The main weakness remains physical damage, with 71 and 74 complete misses out of 432 damaged products. The benchmark informed development and still needs independent validation.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --item-vacancy "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--cell-boundaries` for the preceding configuration.
