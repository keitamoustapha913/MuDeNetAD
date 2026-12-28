# A bend that turns back

One metal tip curved away from its expected line and then returned to it. The [earlier bend model](SITE_ARC.md) missed this on tray 067. Two attempts to redraw the tip against its original background also missed it. Looking at a narrow strip of the actual component worked better.

The shared route selector found stationary repeated components only on the trays. The existing healthy template supplies the component size and extension length. In each aligned view we take a 16 by 32 strip along that extension. We shift columns of healthy examples to simulate a gradual turn followed by a partial or complete return. A small convolutional network sees brightness and vertical contrast. It learns to distinguish these examples from healthy strips.

We take the lower score of the original and reflected views and require it to exceed every healthy training and validation score. The brightest point in each column estimates the observed path. A median healthy example supplies the expected path and width. We highlight the space between the paths, including their widths, only when the earlier detector made no prediction. This preserves existing warnings. The outline rule and the synthetic transformations are engineered.

## What changed

Both main runs changed only damaged tray 067. The outline covered 160 of 170 marked pixels and included 83 extra pixels, giving 77.48% Dice. All 81 damaged trays now have some overlap. The original false alarm on one healthy tray remains.

| Pushpin structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous pooled | 85.11% | 85.35% |
| Updated pooled | 85.29% | 85.52% |
| Updated mean per damaged tray | 79.70% | 80.40% |
| Worst pooled after removing one photo | 84.89% | 85.14% |

The result depends on the training procedure. With healthy strips as photographed, starts 42 and 7 recovered the bend. Starts 43 and 8 missed it and added two and one healthy warnings respectively. Averaging the lower orientation scores from four consecutive starts beginning at 42, 7, 17 and 23 recovered the bend in each group but added one, two, two and zero healthy warnings. The false alarms involved straight tips at a slight angle.

## Learning the difference between tilt and bending

We added 4,500 straight but tilted examples to the healthy class alongside the original views. Each column shifts in proportion to its distance from the base. This changes the angle without introducing a turn. In a single-network trial the bend passed for starts 42, 7, 43, 8, 17 and 23. Starts 42 and 23 each added a healthy alarm.

The revised detector averages two networks after taking each network’s lower orientation score. We calibrate that average on healthy training and validation strips. These are raw scores, so a larger number only has meaning relative to the limit for the same pair.

| Starts | Healthy calibration limit | Bend score | Highest healthy test score |
|---|---:|---:|---:|
| 42, 43 | 1.3151 | 7.2664 | 0.8319 |
| 7, 8 | 0.2388 | 8.7382 | −0.1466 |
| 17, 18 | 2.8994 | 2.9028 | 1.2016 |
| 23, 24 | 1.4623 | 6.0227 | 1.4181 |

The last two pairs are checks on this stage only. The bend barely passed for the third pair and the highest healthy score nearly triggered the fourth. All pairs used the same healthy photos and the same development benchmark. The result rests on a single recovered photo.

## Reproduction

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories. The first command refits the new stage and checks the archived counts. The second replays earlier counts and checks areas against the original annotations. The development examples informed the design, so these checks cannot establish performance on unseen data.

```bash
python -m normal_parts.site_sweep_check "${roots[@]}"
python -m normal_parts.site_sweep_results "${roots[@]}"
python -m unittest tests.test_site_sweep
```
