# Separating a dark patch from an oversized object

Two breakfast boxes exposed opposite mistakes. In the first run the inspector marked 58,480 pixels for a 4,034-pixel stain on 037. On 024 the predicted area missed the entire oversized fruit. In the second run it covered much of the compartment instead.

## Comparing local brightness

The [dimming experiment](normal_parts/shared_dimming.py) trains a small convolutional network on synthetic dark patches and compares it with changes in brightness relative to healthy images. Both approaches mistakenly shrank large logical warnings. In the first run the neural control reduced logical Dice to 66.96% and the simple relative measure reduced it to 76.97%. We excluded the neural control from live predictions.

The selected check measures peak darkness relative to normal validation maxima inside each discovered compartment. All measurements use quarter resolution. When a nine-pixel window is unusually dark compared with the mean training image, we check the area of dark material at two scales using the brightest color channel. Both areas must exceed a third of the relative darkness area. We shrink an existing warning only if it covers more than twice that area and the relative peak exceeds 105% of its validation maximum. With no warning, we require strong absolute darkness and local contrast together. These tests compare areas and can confuse separate patches.

In run 42 this recovered part of 028 and tightened 029 and 037. It reduced correctly highlighted pixels on 029 from 4,310 to 3,382 and on 037 from 4,034 to 3,561 while removing many extra pixels. In run 7 it left every prediction unchanged.

## Learning where objects fit

The [extension check](normal_parts/shared_overhang.py) reuses the [landmark network](normal_parts/area_landmarks.py) and [boundary measurements](normal_parts/site_material_range.py). Normal photos teach the detector recurring object centers, an expected count and a typical radius. We find places near the compartment where strong color rarely occurs. For a normal landmark count, unusually many colored pixels in that space suggest an object may extend beyond its typical boundary.

We measure distances from the nearest implicated center and use the 95th percentile as the radius when it exceeds the normal radius. Allowing this rule to initiate warnings incorrectly flagged healthy photo 041 in both runs. We only revise an existing warning. On 024 the new outline covers 24,025 of 28,275 defective pixels with 27,145 predicted pixels. In the second run this loses 589 correct pixels but removes over 54,000 predicted pixels.

| Breakfast box check | Structural Dice | Mean per damaged photo | Hits out of 90 |
|---|---:|---:|---:|
| Previous | 81.73 / 80.59% | 38.97 / 38.50% | 52 / 52 |
| Dimming | 83.54 / 80.59% | 40.38 / 38.50% | 53 / 52 |
| Also median radius | 84.44 / 81.83% | 41.21 / 38.83% | 54 / 52 |
| Also 95th percentile radius | **84.64 / 82.04%** | **41.34 / 38.96%** | **54 / 52** |

Pairs give seeds 42 and 7. These rules were selected retrospectively. Neither stage changed logical or healthy counts. The gain depends on a few large errors. The model still relies on engineered rules and needs blind evaluation.

## Reproduction

Set ROOT to the extracted breakfast box directory. The checks refit each new stage from healthy training and validation photos and compare proposals on 275 test photos to saved scores and pixel counts. Reports reuse earlier predictions and unchanged categories. This check does not refit the entire preceding pipeline.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_dimming_check "$ROOT" "$seed" --verify
  python -B -m normal_parts.shared_overhang_check "$ROOT" "$seed" --verify
done
python -B -m normal_parts.shared_dimming_report
python -B -m normal_parts.shared_overhang_report
python -B -m unittest tests.test_shared_overhang
```
