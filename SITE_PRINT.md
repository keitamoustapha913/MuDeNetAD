# Separating missing print from misplaced artwork

On bottle 031 the defect covered 307 pixels. One run highlighted 19,793 pixels and the other missed it entirely. A recognizable label can move slightly between photographs, so comparing whole regions can bury the evidence of a missing detail.

The [independent detail tracker](SITE_ANCHOR.md) checks whether the artwork moved relative to its surroundings. We now combine this with the [aligned appearance model](IMPRINT.md). Neural landmarks from healthy images locate recurring parts. For each appearance group we align normal crops with translation and rotation before estimating how much color variation to allow at each pixel.

We rank parts by their lowest match score on healthy validation images. This measures alignment reliability, without requiring the name or position of a label. A local difference must exceed twice the normal peak on the most reliable part or three times the normal peak on another part.

When the earlier mask is empty we can use this local warning directly. Otherwise a displacement alarm protects the existing prediction. We accept a larger local warning or replace a broad prediction when the surroundings still match, movement is within twice the validation maximum and the detail score falls below 95% of the validation minimum. These multipliers and the area comparison are engineering choices. A larger area alone does not establish overlap.

## Juice bottle results

Each pair gives percentages for seeds 42 and 7 except for counts. Mean Dice gives each of 94 damaged images equal weight.

| Experiment | Pooled structural Dice | Mean structural Dice | Complete structural misses | Complete logical misses |
|---|---:|---:|---:|---:|
| Previous | 66.24 / 67.92 | 42.81 / 44.36 | 28 / 28 | 0 / 0 |
| Fill blanks above twice the normal peak | 67.27 / 68.95 | 58.41 / 59.92 | 8 / 8 | 0 / 0 |
| Also require stronger evidence on less reliable parts | 67.30 / 68.73 | 57.48 / 56.48 | 9 / 14 | 0 / 0 |
| Also replace warnings for weak detail with matching surroundings | 69.44 / 69.36 | 61.61 / 58.43 | 9 / 14 | 0 / 0 |
| Allow larger local masks without protecting displacement | 70.83 / 69.96 | 65.16 / 60.61 | 9 / 14 | 7 / 6 |
| Protect displacement when replacing warnings | **70.50 / 69.65** | **64.84 / 60.31** | **9 / 14** | **0 / 0** |

The simple blank fill flagged four healthy bottles at seed 42. The selected version kept the previous two false alarms per run. On 031 it covered 258 correct pixels out of 271 predicted at seed 42. Narrowing masks can cost coverage. On 041 that run went from 1,254 correct pixels to 841 out of 1,274.

All five fresh detail tracker checks matched the archive. Only structural bottle records changed, 37 and 29 respectively. The experimental pipeline still clears 13 of 15 pooled thresholds. Benchmark failures guided the design. These results do not establish blind generalization.

## Reproduction

Run `python -m normal_parts.site_print_results` for the comparisons and `python -m unittest tests.test_site_print` for the decision tests. The live entry point is `normal_parts.site_print.inspect`. The replay uses the existing site anchor and rotated imprint archives. Only the normal training images from the bottle collection qualified for the detail tracker.

To regenerate evidence use `python -m normal_parts.site_anchor_check ROOT1 ROOT2 ROOT3 ROOT4 ROOT5` and `python -m normal_parts.imprint_check BOTTLE_ROOT 42 OUT_DIR --rotate` with an existing output directory, then repeat the latter with 7. Fresh fits reproduced the normal calibration limits, match statistics within numerical tolerance and exact area and intersection counts on all 330 bottle photographs per seed.
