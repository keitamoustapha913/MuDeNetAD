# Finding compartments by measuring what stays constant

The previous [inventory transfer experiment](SITE_EDIT_TRANSFER.md) missed 41 of 91 logical pushpin cases and flagged 12 of 138 healthy trays. Individual pins move and rotate. The amount of colored material on each side of a divider stays surprisingly consistent.

## Discovering the layout

The [detector](normal_parts/site_stable_cells.py) resizes photos to 96 by 96. It measures the range across color channels at each pixel and subtracts the typical healthy range plus a noise allowance of 25. For each possible vertical cut it measures what fraction of this foreground falls to the left. It repeats the measurement above every horizontal cut.

We look for local minima in the spread of these fractions across healthy training photos, normalized by the square root of the mean fraction times its complement. Candidate cuts must have normalized spread below 0.04 and leave over 5% of the mass on either side. We reject narrow or irregular partitions and cells whose foreground standard deviation exceeds 15% of their mean.

On 372 healthy pushpin photos this found cuts at columns 21, 39, 57 and 75 and rows 35 and 63. The resulting 15 compartments came from the images. We supplied neither the coordinates nor the number of compartments. The same procedure declined bottles. The fixed thresholds, choice of color measurement and assumption of an axis-aligned grid remain engineered.

## Two learning tasks

1. **Contents.** A convolutional network learns three cases from healthy compartments. We erase the foreground, leave it alone or superimpose a second sample. The network sums local features and predicts the most likely case. We mark the compartment when empty and the visible foreground when overfilled.
2. **Dividers.** A second network compares narrow color profiles at learned boundaries with profiles through nearby cell interiors. It learns whether a strip looks like a boundary. When a boundary resembles the interior we mark a two-pixel strip along the expected divider.

Both checks use healthy validation data to set alarm limits. The first prototype let empty and excess alarms fire together. At seed 42 the excess mask overwrote empty cells, dropping pooled Dice to 19.95%. Choosing the strongest class before applying its threshold fixed this error. We developed the divider check after inspecting the remaining misses. These are retrospective results.

## Pushpin logical results

Fresh training from disk at seeds 42 and 7 produced the same scores for each new method. Healthy alarms count against pooled Dice.

| Check | Pooled Dice | Mean per logical photo | Cases with overlap out of 91 | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|
| Previous pattern fallback | 54.34 / 54.37% | 19.24 / 18.82% | 50 | 12 |
| Foreground amount below half or above 1.5 times its usual value | 91.72% | 75.04% | 78 | 0 |
| Contents network | 91.72% | 75.04% | 78 | 0 |
| Divider network alone | 1.31% | 9.75% | 13 | 0 |
| Contents network with brightness check | 91.82% | 84.78% | 91 | 0 |
| Both networks | 91.82% | 84.78% | 91 | 0 |

The two neural checks reproduced the masks of the simpler comparisons on these photos. The brightness check measures the median peak brightness of the weakest color channel along each strip and compares it with the lowest healthy observation. The strongest evidence is for layout discovery. There is no measured neural advantage over the simpler decisions here. The 13 divider defects are small, so they contribute little to pooled Dice despite making a large difference to individual photos.

## Five-product logical replay

The optional route preserves mobile, paired and regional transfer predictions. Only pushpins and bottles reached the new discovery step. We reran those two collections and reused in-memory results for the unchanged paths, including the bottle fallback. The scorer checked reference pixel counts against the existing evaluation before pooling.

| Method | Pooled logical Dice | Mean per logical photo | Overlap out of 561 | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|
| Previous transfer route | 77.942 / 78.794% | 55.187 / 55.461% | 433 | 23 / 25 |
| Add contents network | 81.999 / 82.714% | 64.239 / 64.580% | 461 | 11 / 13 |
| Add both networks | 82.015 / 82.729% | 65.818 / 66.159% | 474 | 11 / 13 |

The experimental route now clears 80% pooled logical Dice across all five together. Bottles still score 52.64 / 52.63% and account for 62 of 87 complete misses. This experiment evaluates logical localization only. It does not replace the audited hybrid model or establish generalization to unseen products.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_stable_cells_check "${roots[4]}" "${roots[0]}"
python -m normal_parts.site_set_route "${roots[@]}" --cells
python -m unittest discover -s tests -p 'test_site_stable_cells.py'
```
