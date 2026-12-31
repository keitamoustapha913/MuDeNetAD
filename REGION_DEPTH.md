# Which pixels belong inside a moving material?

The [previous check](INTERIOR_FLOW.md) depends on saturation and a 22-pixel margin. Both can change with product appearance or camera scale. This experiment replaces that selection while keeping the region discovery, two density models, smoothing and outline method. It runs after the periodic texture stage, with the fixed selection retained as a comparison.

## Learning where to look

We sample equal numbers of pixels inside and outside the region discovered from healthy training photos. A small neural classifier sees only the three color channels and predicts where a pixel came from. Its labels are approximate because the contents move within the region. Across 62 healthy validation boxes, balanced accuracy for predicting this region membership was 90.77% / 89.82% at seeds 42 / 7. This measures agreement with the discovered region. Object identities have no human labels here.

We form two masks. One uses positive network scores and the other uses scores above the median over healthy training crops. After filling small gaps we measure distance to the nearest outside pixel, treating the crop boundary as missing context. Otsu's method separates shallow and deep locations in the distribution of positive training distances. Both fits selected depths of 15 and 11 grid steps respectively. Each step spans three input pixels.

For each mask we divide each density model's smoothed response by its own highest healthy validation response. Both density models must exceed one at the same location within the same mask. We take the larger of the two agreed scores at each location before outlining. We only fill empty incoming predictions.

## What changed?

| Damaged box | Fixed Dice | Learned Dice, seed 42 | Learned Dice, seed 7 |
|---|---:|---:|---:|
| 057 | 62.68% | 56.42% | 57.07% |
| 058 | 72.45% | 71.91% | 71.91% |
| 059 | 53.81% | 53.17% | 53.17% |
| 073 | 0% | 56.01% | 54.36% |

Only the positive-score selection found 058. Only the median selection found 057 and 059. The additional detection in 073 covers 892 / 851 of 1,043 annotated pixels, with 2,142 / 2,088 predicted pixels. Dice fell for each of the three previous outlines. The gain comes from improved coverage.

Only breakfast boxes qualified across the five products. A separate fit exactly reproduced the recorded breakfast box thresholds, alarms and pixel counts. The two configurations share density models. Prior stages use saved counts. The two confidence rules, morphological closing and outline procedure remain engineered. Exploring thresholds on these photos makes this a retrospective comparison. The [progress report](FIVE_PRODUCT_PROGRESS.md) gives the full replay totals.

## Reproduce in the vision environment

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.region_depth "${roots[@]}" | cmp - normal_parts_region_depth_results.json
python -B -m normal_parts.region_depth_results "${roots[@]}"
```

For inference fit `normal_parts.region_depth.inspector(root, seed)` once per product in place of the fixed interior inspector. Pass the image and earlier boolean mask to the resulting function.
