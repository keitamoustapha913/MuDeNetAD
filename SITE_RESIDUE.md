# When the predicted sizes disagree

After [learning local inventories](SITE_ORBIT.md), 254 / 245 of 432 damaged photos still had zero overlap. Breakfast boxes had the largest aggregate structural pixel error. A single screw bag also exposed a problem with broad warnings. Two earlier fits covered 127,145 and 1,653 pixels for a defect of 928 pixels. The smaller warning missed it entirely.

## Testing local color and texture

Resize to 224 square and learn a separate distribution for each of 16 equal regions. Quantize smoothed color into 32 bins per channel. Measure texture by averaging absolute deviations from a local grayscale mean, then quantize the square root into 16 bins. For each pixel record distance to the nearest occupied bin and log frequency for both color and joint color and texture.

Reserve the last 96 normal training photos per collection for synthetic changes. Each provides a clean crop, blur or noise, a brightness change and a color change. Train one shared convolutional network per start using the [small spot objective](SITE_MICRO.md). For a matched color-only control duplicate the first two channels and keep the training examples and architecture fixed. Calibrate each model against the strongest five-by-five average response on normal validation images per collection.

We expected texture to help. With both fits required to exceed their validation maxima on blank masks, an outline cutoff of 15% of peak and no other changes, the texture model left 235 / 229 physical misses and 35 / 37 good alarms. Color alone left 226 / 226 misses and 32 / 33 alarms. The simpler input performed better here. Replacing every larger prior warning with the confirmed smaller color proposal reduced pooled logical Dice to 70.07 / 69.35. Normal-looking parts can form an invalid combination even when a small patch looks more unusual.

## Selected combination

* For a blank prediction, require both color networks to exceed 1.5 times their respective validation maxima.
* When both earlier predictions are nonempty and the larger has over four times the area, use the color proposal if both networks exceed their normal maxima. Otherwise use the smaller prior prediction.
* In other cases keep the original mask. Each start supplies its own neural outline above 15% of peak.

These are engineered decisions. The two outputs now use both upstream starts. They are correlated comparisons, not independent replications. The thresholds and alternatives were examined on this development benchmark.

## What contributed to the improvement?

Values pair starts 42 and 7 across all five collections. Mean Dice weights damaged photos equally.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Physical misses | Good alarms |
|---|---:|---:|---:|---:|
| Previous | 56.71 / 57.48 | 22.99 / 24.45 | 254 / 245 | 21 / 23 |
| Size comparison only | 58.09 / 58.30 | 22.99 / 24.62 | 255 / 244 | 21 / 23 |
| Color on blanks only at 1.5 | 56.84 / 57.58 | 23.89 / 25.17 | 248 / 240 | 21 / 23 |
| Both with blank cutoff 1 | 58.50 / 58.71 | 26.44 / 26.90 | 226 / 224 | 32 / 33 |
| Both with blank cutoff 1.5 | 58.38 / 58.55 | 24.27 / 25.71 | 248 / 238 | 21 / 23 |

Most pooled improvement came from resolving large disagreements. Compared with size alone the network reduced misses by seven and six. On screw bag 041 it recovered 699 / 654 annotated pixels while predicting 738 / 685. Pushpins remain weak. Their second structural result declined from 22.55% to 22.20%.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Breakfast box | 84.74 / 84.69 | 65.43 / 65.21 | 81.14 / 81.01 |
| Juice bottle | 85.26 / 85.32 | 57.32 / 59.55 | 81.84 / 82.09 |
| Pushpins | 91.95 / 91.92 | 23.98 / 22.20 | 90.19 / 89.97 |
| Screw bag | 84.25 / 84.24 | 15.09 / 13.95 | 83.30 / 83.25 |
| Splicing connectors | 86.92 / 86.64 | 44.90 / 46.10 | 84.52 / 84.35 |
| All five | 85.84 / 85.77 | 58.38 / 58.55 | 83.37 / 83.31 |

The experimental pipeline retains all ten logical and combined targets. Structural localization remains below target on all five. The stronger standalone detector is unchanged.

## Reproduction

Run `python -m normal_parts.site_residue_check` with the five collection directories. Run `python -m normal_parts.site_residue_results` for the comparisons. The selected replay uses `resolve` with both previous runs. For live masks, prepare the normal training sets in sorted collection order, call `fit` with `control=True` for starts 42 and 7 and pass the two models under keys `raw42` and `raw7` to `inspect` with the corresponding collection's tables and both incoming masks.

Separate live refits of the two color models and two texture models reproduced candidate decisions on all 1,568 photos. For every triggered response the rounded strength and all three candidate area and overlap counts matched the archive. The combined comparison reuses earlier saved counts.
