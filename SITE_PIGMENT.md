# Estimating the extent of a stain from normal examples

After [foreground refinement](SITE_POLISH.md), the detector still missed faint discoloration along reflective components. In screw-bag photo 049 the neural colour model found a small patch in both runs. The earlier threshold rejected the second run's 133 pixels. By comparison, the largest response in healthy validation images covered 65 pixels and one healthy test image produced 130 pixels. This narrow margin makes the result sensitive to calibration.

## How the estimate works

We generated 2,500 artificial tints per seed on 96-pixel square crops from healthy images. The colour, strength, shape and blur vary. The known shape supplies a target for each example. We kept 2,371 and 2,366 crops with an observable response and computed Dice for expansion radii of 0, 1, 2, 4 and 6 pixels.

On a new image the [neural colour classifier](COLOUR_SUPPORT.md) supplies a score at each pixel. We measure the region's area, peak, average and the fractions above two score levels. Nearest neighbours in that standardized feature space estimate expected Dice at each radius. This is a learned size correction on top of a neural classifier. It uses no real defect masks for fitting.

Several rules remain engineered. The region must exceed twice the largest healthy validation area. If the estimate calls for growth, preserve at least the existing area where possible. If even the largest expansion is smaller than the existing warning, replace it only when the synthetic neighbours favour the raw region over the largest expansion. Areas do not establish spatial overlap. This check currently runs on the learned mobile route.

## Screw-bag evaluation

| Structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous | 81.66% | 80.91% |
| Raw region within area limit | 81.01% | 80.21% |
| Fixed two-pixel growth within limit | 81.42% | 80.62% |
| Learned radius without area checks | 78.34% | 77.90% |
| Learned radius within limit | 81.60% | 80.95% |
| Learned radius with existing area checks | **82.29%** | **81.54%** |

Mean Dice per damaged bag rose from 71.60% and 71.87% to 73.065% and 73.856%. Both runs missed 6 of 82 defects. In 049 the refined predictions covered 484 and 468 of 835 marked pixels. Smaller warnings can lose coverage. In 056 the first run went from 527 correct pixels out of 1,508 predicted to 318 out of 472. Logical scores and healthy alarms did not change. Both runs pass 14 of 15 pooled targets across all five products.

Benchmark inspection informed the rules. These results require independent validation. Run `python -m normal_parts.site_pigment_results` for the comparisons and `python -m normal_parts.site_pigment_check BAG_ROOT` to refit and verify all 42 estimates. The live entry point is `normal_parts.site_pigment.inspect`.
