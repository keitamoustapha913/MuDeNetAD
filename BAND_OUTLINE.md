# Which pixels show the material itself?

The [obstruction detector](BAND_INTRUSION.md) left a large source of error on bottles with broad colour changes. On damaged bottle 045 the first run marked 49,157 pixels for a 37,058-pixel defect. The projection included glass beneath the material. The rectangular regions used to track moving labels also missed their physical edges.

## Estimating the boundary

Average the registered normal images in each learned appearance group. Measure how much these averages vary at each pixel. Where the contents are visible, their changing colour helps distinguish them from stationary packaging. Use the largest contour above 20% of peak variation, closing small gaps first. Fill the contour so moving labels can be removed at their observed positions.

For each tracked patch, align a wider view on every fourth normal training image and take the median. Search near each side for the strongest average colour change across the middle half of the patch. Use these four offsets when subtracting the patches in a new image. The shape and edge positions come from normal photographs. The search ranges, rectangular patch assumption and decision rules are engineered.

## Protecting logical predictions

Consider only previous warnings covering over half the material region with symbol similarity at least 95% of the normal floor and more than twice the validation maximum of unusual pixels in the neural blend model. A familiar liquid paired with the wrong symbol can also meet these conditions. Preserve the existing warning if any normal appearance group fits within the validation range. Also preserve it if the average difference between brightest and darkest colour channels falls below three quarters of the normal minimum, as happens on empty bottles.

## Results

Pairs show seeds 42 and 7. The three contour thresholds use the corrected label edges.

| Method | Bottle logical Dice | Bottle structural Dice |
|---|---:|---:|
| Previous | 90.07% / 90.07% | 82.99% / 84.04% |
| Without the appearance and colour checks | 89.04% / 89.03% | 85.64% / 85.92% |
| Original tracking rectangles at 20% | 90.07% / 90.07% | 84.39% / 84.68% |
| 12.5% of peak variation | 90.07% / 90.07% | 85.62% / 85.91% |
| 25% of peak variation | 90.07% / 90.07% | 85.31% / 85.60% |
| 20% of peak variation | 90.07% / 90.07% | 85.64% / 85.92% |

Only damaged images 045, 052, 055 and 056 changed in either run. All four improved. On 045 the new mask covered 35,786 correct pixels among 39,180 predictions. Across 493,257 marked structural pixels, the runs covered 418,759 and 420,368 among 484,727 and 485,198 predicted pixels.

This gain depends on four large defects. Mean structural Dice per damaged photo reached only 71.34% and 71.24%, with six complete misses per run. Benchmark errors guided the comparisons. The results need independent validation.

## Reproduction

Fresh fits produced byte-identical candidate count archives to the cached material profiles at both seeds. The first command replays all 1,568 photographs per seed. The other four products retain the previous predictions because only bottles qualified for the earlier material profile.

```sh
python -m normal_parts.band_outline_results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
folder=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.band_outline_check "$HOME/Downloads/juice_bottle" "$folder" "$seed"
done
python -m normal_parts.band_outline_results "$folder"
python -m unittest tests.test_band_outline tests.test_band_intrusion tests.test_material_profile tests.test_track_residual tests.test_layer_extent
```
