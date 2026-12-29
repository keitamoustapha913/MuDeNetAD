# Preserving holes in unexpected parts

The [previous detector](SITE_TURN_REVIEW.md) drew solid outlines around some unexpected parts. Three outlines included background visible through real openings. Filling these holes increased the number of pixels flagged incorrectly.

With `--aperture`, a small convolutional network learns from brightness profiles sampled from the center outward on healthy compact parts. Training varies the scale and noise and sometimes fills the center to simulate a solid part. Healthy validation profiles set the confidence cutoff at the first percentile. A directional edge check refines the center and radius. The proposed disk must fit inside the prediction and occupy less than half its area. Only unchanged predictions originating from the edge detector qualify.

## Screw bag replay

We replayed 341 photos per seed using saved upstream predictions. Seven outlines qualified at seed 42 and six at seed 7. Only structural cases 066, 070 and 079 changed in each run. Refitting the network reproduced the exploratory weights. The brightness control used the peak brightness minus the average of the four innermost samples with the same calibration percentile and outline refinement.

| Method | Structural Dice, seed 42 / 7 | Mean per damaged photo, seed 42 / 7 |
|---|---:|---:|
| Previous | 80.413 / 81.571% | 73.100 / 73.207% |
| Brightness control | 80.729 / 81.621% | 73.412 / 73.260% |
| Learned opening | 80.762 / 81.928% | 73.495 / 73.610% |

The learned check removed 1,367 and 1,364 incorrectly flagged pixels while losing 61 and 51 correctly flagged pixels. Healthy and logical predictions stayed unchanged. Structural misses remained at 2 and 3 of 82. The gain comes from more precise outlines on three known defects. Benchmark errors guided the design, so independent evaluation remains necessary.

See the [five-product totals and command](SITE_INVENTORY_TOTALS.md) for reproduction. The other four products retain the previous counts.
