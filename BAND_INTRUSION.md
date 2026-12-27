# Finding obstructions across a material boundary

After the [pushpin work](SLOT_TRACE.md), bottles and screw bags remained below the structural target. On physically damaged photos, bottles had 228,139 and 216,697 incorrectly included or missed pixels across seeds 42 and 7. Bags had 82,695 and 88,866. Several of the largest bottle errors involved objects crossing the liquid surface. On bottle 023 the previous detector highlighted only 1,965 and 2,042 of the 8,166 marked pixels.

## Learning from normal examples

The earlier [material profile](MATERIAL_PROFILE.md) identified a boundary and appearance groups from normal photographs. Only bottles qualified for that profile. Take a crop around the boundary using the distance from the edge of the registered product to the boundary as the scale. In this experiment the crop was 238 by 193 pixels.

Train a convolutional network on 64-pixel square patches from 335 normal images. Give it both the observed patch and the average normal appearance for that group. Leave a quarter of patches unchanged. On the others simulate obstructions using tilted rectangles with varying width, length, shading, transparency and blur. The target comes from the artificial mask. At inference choose the reference group that best matches the material side of the crop.

The 54 good validation images establish the largest areas above network logits 2 and 4. Require more than twice the first maximum and more than the second maximum. Grow predictions above logit 2 into connected areas above zero. Restrict changes to previous warnings covering at most one third of the learned material region. If less than 5% of the strong pixels lie clearly above the boundary, require a strong area at least twice as large as the previous warning. This protects existing fill and compatibility warnings. These rules and the synthetic shapes were designed by hand.

## Bottle results

Each pair shows seeds 42 and 7 on the same images.

| Method | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Previous | 89.90% / 89.94% | 76.74% / 77.36% | 88.18% / 88.32% |
| Grow without protecting prior warnings | 80.83% / 81.23% | 66.71% / 66.22% | 79.14% / 79.43% |
| Strong pixels alone with protection | 90.04% / 90.02% | 82.17% / 82.92% | 89.02% / 89.11% |
| Grow above logit 1 with protection | 90.08% / 90.09% | 82.88% / 83.74% | 89.14% / 89.27% |
| Grow above zero with protection | 90.07% / 90.07% | 82.99% / 84.04% | 89.13% / 89.28% |

Both runs changed 37 predictions. On 023 the new masks overlapped 7,672 and 7,635 marked pixels. Mean structural Dice per damaged photo rose from 58.03% and 57.84% to 70.98% in both runs. Complete physical misses fell from 14 and 12 to six each. Neither run flagged a good bottle.

All 142 logical cases had some overlap, up from 138 and 139. Logical Dice decreased on individual photos 098, 109, 115 and 119 in both runs. The 85% structural target remains open. Test failures influenced development and threshold selection. Repeating this benchmark cannot establish blind generalization.

## Reproduction

The first command replays all five collections. The remaining commands refit the eligible upstream models and obstruction networks from normal photos. Both runs reproduced byte-identical candidate count archives compared with training the obstruction network using the cached material profile. The other four products retain their earlier predictions.

```sh
python -m normal_parts.band_intrusion_results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
folder=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.band_intrusion_check "$HOME/Downloads/juice_bottle" "$folder" "$seed"
done
python -m normal_parts.band_intrusion_results "$folder"
python -m unittest tests.test_band_intrusion tests.test_material_profile tests.test_track_residual tests.test_layer_extent
```
