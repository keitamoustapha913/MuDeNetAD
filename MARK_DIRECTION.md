# Following a split along its observed direction

The [hidden-center predictor](MARK_PREDICTION.md) found four suspicious points on two tears in breakfast photo 052. Three nearby points already traced one tear. A single point on the longer tear gave only a small disk of coverage. The [contrast search](MARK_CONTRAST.md) had estimated a direction at every point to sample the network input. We discarded it when drawing the mask.

An earlier attempt to compare color and texture in wider concentric rings with their five nearest healthy patches failed to flag the remaining selected fruit misses above the validation maximum. Rescoring shifted patches along the tear also added background. We kept the warning criterion unchanged.

## Recovering the shape

After a warning, keep only the points above the healthy support threshold. Check which of their original disks touch or overlap. Draw a disk at each of these points. For each isolated point draw the ellipse inscribed in the aligned 33 by 21 patch, using the long axis already estimated from the local contrast. Clip the result to the learned material and restore the camera orientation.

The neural predictor selects the supporting points. The direction comes from local image curvature. The rule for isolated points and the outline geometry are engineered. We explored the axis lengths on this benchmark and retained the patch dimensions. The method cannot issue new warnings.

## Direction and overlap controls

Both seeds gave the same result on 052. There were 1,169 annotated pixels.

| Shape | Correct pixels | Predicted pixels | Dice |
|---|---:|---:|---:|
| Original disks | 592 | 1,100 | 52.18% |
| Isolated ellipses across the measured direction | 696 | 1,327 | 55.77% |
| Aligned ellipses everywhere | 806 | 1,647 | 57.24% |
| Aligned ellipses at isolated points | 801 | 1,326 | 64.21% |

The isolated rule recovered 209 more damaged pixels at a cost of 17 more healthy pixels than disks. Extending all detections recovered another five damaged pixels but included 316 more healthy pixels than extending only isolated detections.

Before applying the empty-mask guard, mean Dice over the five structural warnings at seed 42 increased from 37.06% to 42.20%. Over three warnings at seed 7 it increased from 49.21% to 51.41%. The isolated prediction on 021 worsened at both seeds. An earlier stage already handled that photo. The [new proposal counts](normal_parts_mark_direction_results.json) reuse the fitted predictors and unchanged search results. All 13 warning masks across the two seeds agreed pixel for pixel after undoing each of three quarter turns.

## Effect on the development benchmark

The historical replay applied only the change on 052. Each pair lists seeds 42 and 7.

| Measure | Disks | Directional support |
|---|---:|---:|
| Breakfast mean structural Dice | 66.220% / 65.504% | 66.354% / 65.638% |
| Breakfast pooled structural Dice | 89.386% / 89.432% | 89.394% / 89.439% |
| Five-product mean structural Dice | 74.714% / 74.577% | 74.742% / 74.605% |
| Five-product pooled structural Dice | 88.571% / 88.593% | 88.576% / 88.598% |

All 15 pooled thresholds held. The eight remaining breakfast structural misses at each seed were unchanged. This one-image improvement is retrospective. A fresh complete evaluation and transfer to new products are separate checks.

## Reproduction

Use the five roots from [the setup notes](LIVE_INVENTORY.md). The first command fits the isolated detector for each shape and both seeds. The second runs the full detector and compares the output with the replay.

```bash
for shape in disk cross all aligned
do
    python -m normal_parts.mark_prediction_check --footprint "$shape" "${roots[@]}"
done
for seed in 42 7
do
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
```
