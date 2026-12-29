# Which region would bring the photo closer to normal?

The [visual pattern network](SITE_SWAP_INVENTORY.md) struggled to assign a photo-wide imbalance to the right location. We tested a direct alternative. At each grid position we temporarily replace a square region's pattern counts with their healthy means at those positions. We score how much that reduces the photo's squared distance from normal, accounting for correlations between counts. No pixels are generated.

For the total deviation vector d, regional deviation r and regularized inverse covariance P, the reduction equals rᵀP(2d − r). The [implementation](normal_parts/site_swap_repair.py) computes all windows by summing local deviations with zero padding. Tests compare this shortcut with explicit replacement, including windows crossing edges.

## Learning the region size

We compare fixed widths of 1, 3, 5, 7 and 11 cells, equal weighting and a learned weighted average. Five softmax weights train to rank edited cells above untouched cells in the same simulated photo. Each rotation uses four products for learning the weights. The fifth supplies healthy reference statistics and validation thresholds. We use the same splits, block edits and raw validation maximum as in the visual pattern experiment.

A large window can generate larger changes simply because it contains more cells. The second fit divides each score by the nominal window area before training and inference. This includes zero padding in the denominator. Without this adjustment the one-cell weight ranged from 0.769 to 0.839. With it the three-cell width received the largest weight in all ten fits.

## Logical localization on the five held-out products

All rows use raw alarms. Hits require positive overlap. Pairs show seeds 42 and 7.

| Method | Pooled Dice | Mean Dice | Hits of 561 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|
| Width 1 | 33.48% | 19.15% | 209 | 14 |
| Width 3 | 35.07% | 19.13% | 208 | 35 |
| Width 5 | 32.84% | 16.49% | 217 | 39 |
| Width 7 | 30.57% | 13.50% | 201 | 29 |
| Width 11 | 27.08% | 10.78% | 186 | 30 |
| Equal weights | 29.29% | 13.51% | 209 | 24 |
| Learned weights | 31.92 / 31.85% | 15.83 / 15.83% | 202 / 203 | 15 / 15 |
| Equal weights after area adjustment | 33.89% | 18.39% | 207 | 15 |
| Learned weights after area adjustment | 35.44 / 35.38% | 20.14 / 20.05% | 212 / 212 | 17 / 17 |

| Product | Adjusted learned pooled Dice | Hits | Healthy alarms |
|---|---:|---:|---:|
| Juice bottle | 52.64 / 52.63% | 80/142 | 1/94 |
| Breakfast box | 56.98 / 57.17% | 65/83 | 3/102 |
| Screw bag | 0.00 / 0.00% | 0/137 | 0/122 |
| Splicing connectors | 3.52 / 3.48% | 17/108 | 1/119 |
| Pushpins | 54.34 / 54.37% | 50/91 | 12/138 |

The adjusted fit improved slightly over width 3 while roughly halving its healthy alarms. Width 1 still raised fewer alarms. The adjusted fit missed every logical bag case. Replacing a region with a fixed mean may be inappropriate for freely moving parts. This remains a hypothesis. The comparison measures development performance and leaves the shared inventory model unchanged.

## Reproduction

Use the [same five roots in the same order](SITE_SWAP_INVENTORY.md#reproduction).

```bash
python -m normal_parts.site_swap_repair "${roots[@]}"
python -m normal_parts.site_swap_repair "${roots[@]}" --per-cell
```

The report alternates raw and multi-scale agreement scores for each width in ascending order, equal weighting and the two learned mixtures. It also prints fitted weights for each held-out collection.
