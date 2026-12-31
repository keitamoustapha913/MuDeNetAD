# How fine must an outline be?

The standalone [quantity detector](ADJACENT_INVENTORY.md) paints a region of the image whenever it raises an alarm. Even perfect decisions cannot express an arbitrary outline that way. We used the annotations from all 993 defective photos to calculate how much this limits localization. **These are optimistic limits, never model scores.** Healthy photos are assumed to receive no alarms. No annotation enters model training or inference.

## The existing eight-by-eight grid

The renderer expands the binary zone mask to cells, resizes with bilinear interpolation and thresholds at 0.5. If a single zone contributes more than 51% of the interpolated weight, its decision fixes that pixel. We let all other pixels match the annotation perfectly, including uncertain boundaries. This makes the limit optimistic. We then choose the best union of fixed interiors. We verified the bound on small grids by trying every possible mask.

| Product | Logical pooled limit | Structural pooled limit | Combined pooled limit |
|---|---:|---:|---:|
| Juice bottle | 75.91% | 69.41% | 75.12% |
| Breakfast box | 85.38% | 84.64% | 85.21% |
| Screw bag | 87.41% | 48.01% | 86.63% |
| Pushpins | 76.52% | 26.31% | 75.95% |
| Splicing connectors | 90.29% | 64.43% | 88.94% |

Every structural limit falls below 85%. The whole-zone output also prevents the logical target on bottles and pushpins. These limits apply only to this experimental renderer. The integrated inspector produces finer masks.

## Smaller independent tiles

We also partitioned each photo into square tiles from the top left, clipping partial tiles at the edges. Each tile can be selected independently. The following percentages are exact best structural Dice for these partitions. Each pair shows pooled Dice followed by the mean of the best Dice on each damaged photo. The two objectives are optimized separately.

| Product | 12 pixel tiles | 6 pixel tiles | 3 pixel tiles |
|---|---:|---:|---:|
| Juice bottle | 91.83 / 80.36 | 95.74 / 88.82 | 98.00 / 94.53 |
| Breakfast box | 96.34 / 83.34 | 98.11 / 90.82 | 99.08 / 95.62 |
| Screw bag | 84.04 / 76.93 | 91.70 / 87.67 | 95.86 / 93.46 |
| Pushpins | 68.14 / 60.34 | 82.17 / 76.88 | 91.10 / 88.24 |
| Splicing connectors | 88.65 / 73.81 | 94.17 / 85.20 | 97.15 / 92.78 |

For a given Dice score, adding a tile improves it exactly when the fraction of defective pixels inside the tile exceeds half the current score. Sorting by this fraction and taking the best prefix gives the optimum. Empty tiles cannot help. Pooled optimization sorts across images, keeping tiles from different images distinct.

Three pixels was the only tested tile size with enough capacity for both structural goals on every collection. On pushpins even this allows little margin for errors. This favors a fine output decoder with a separate path for broader context. Improving resolution alone cannot address a failure to identify which object is wrong.

## Reproduction

Pass the five product directories in the vision environment. Saved results are [zone_capacity.txt](zone_capacity.txt) and [tile_capacity.txt](tile_capacity.txt). Both sets of annotation totals matched the five-product reference for each split.

```bash
python -B -m zone_capacity "${roots[@]}"
python -B -m tile_capacity "${roots[@]}"
python -B -m unittest tests.test_zone_capacity
```
