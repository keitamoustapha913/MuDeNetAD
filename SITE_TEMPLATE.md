# Comparing each connector end with an aligned healthy example

The [body inventory check](SITE_JOINT.md) improved large outlines. It still missed 19 / 17 damaged connectors completely. On photo 022 a broken edge occupied 2,308 pixels. Both runs left the prediction empty. On 084 the first run covered only 807 of 2,314 pixels of a damaged tab. These errors call for different outlines.

## Learning a reference frame

Reuse the [normal connection model](BRIDGE.md) to estimate the axis, depth, spacing, size groups and number of attachment positions. Only connectors qualified. Extract both ends from each training photograph and reflect the second so their faces point in the same direction. Group them by the nearest expected body height.

For each size group, take the median image and select the channel with the highest mean intensity. Register each example to that channel using OpenCV's enhanced correlation coefficient algorithm with rotation and translation. Require a correlation of at least 0.5 and successful alignment on at least 90% of the group. At each location learn the median smoothed color and the 90th percentile absolute deviation, with a floor of 12 intensity units.

Compare a new end to its reference using three measurements averaged over 13 by 13 neighborhoods. Measure absolute color error, the same error divided by normal variation, and loss of color intensity as measured by the difference between the strongest and weakest channels. Normalize each peak by its maximum on good validation examples. Require both ends to align and the strongest variation-adjusted peak to exceed one.

## Deciding how much to highlight

Divide the learned colored height into as many rows as the model found attachment positions. Measure the average missing color relative to the expected color in each row. Let the reference area be the smallest learned colored height times the learned depth.

- For an existing warning larger than the reference area, require at least two rows with a loss above 40% before changing it. Trace the healthy body's central connected region on the median image using 75% of the learned color threshold on the selected channel.
- For smaller warnings and blanks, use a single row if its loss exceeds 40% and exceeds the next largest loss by more than a third. Extend the colored outline toward the transparent side by a quarter of the learned spacing.
- Otherwise use the connected region containing the peak above 25% of its value. Keep the prior mask if the raw error exceeds its validation maximum, or if the existing mask exceeds a third of the reference area while color loss stays below its normal maximum.

Project the selected mask back to the original photograph. The outline choices and thresholds are engineered and were informed by benchmark errors. This stage uses statistical alignment and the learned connection model. It does not establish fully neural reasoning or blind generalization.

## Structural localization on 85 damaged connectors

Pairs give upstream seeds 42 and 7. Both fits selected the same alignment channel and calibration limits. Different upstream masks account for differences between the runs.

| Outline policy | Pooled Dice (%) | Mean per damaged photo (%) | Complete misses |
|---|---:|---:|---:|
| Previous | 82.72 / 81.61 | 51.51 / 51.16 | 19 / 17 |
| Single row only | 84.75 / 83.40 | 54.21 / 53.47 | 19 / 17 |
| Single row and local changes | 85.78 / 84.73 | 58.44 / 57.51 | 16 / 15 |
| Also use a rectangle for a whole end | 85.72 / 84.92 | 58.48 / 57.62 | 16 / 15 |
| Trace whole end at 50% | 84.81 / 84.04 | 58.12 / 57.27 | 16 / 15 |
| Trace whole end at 100% | 85.74 / 84.92 | 58.49 / 57.64 | 16 / 15 |
| Trace at 75%, compact local outline at 40% | 86.27 / 85.47 | 58.11 / 57.25 | 16 / 15 |
| Trace at 75%, local outline at 25% | 86.23 / 85.43 | 58.54 / 57.69 | 16 / 15 |

The 25% local outline gives slightly better per-photo overlap at a small cost in pooled Dice. Both runs recovered photos 022 and 037, and seed 42 also recovered 013. On 022 the new prediction covered 1,425 true pixels in a 1,703-pixel mask. On 037 all 133 true pixels were covered in a 326-pixel mask. Logical predictions and good alarms stayed unchanged. Omitting both local protection checks added one good alarm per run and reduced pooled structural Dice to 84.49 / 83.73%.

## Five-product progress

The experimental detector now passes 12 of 15 pooled targets at both starts. Across all photos logical Dice is 87.77 / 87.77%, structural Dice 79.83 / 79.70% and combined Dice 87.04 / 87.05%. The structural targets on juice bottles, screw bags and pushpins remain open. The connector result at seed 7 clears the target by only 0.43 percentage points.

## Reproduction

The first command takes the five data directories in a Bash array named roots and uses the prior normal support discovery outcome to skip collections without a paired model. The replay uses saved counts. Fresh fits through the live inspector matched all 624 connector decisions and changed pixel counts. Earlier predictions were represented by placeholders of the saved areas.

```bash
python -m normal_parts.site_template_check "${roots[@]}"
python -m normal_parts.site_template_results
python -m unittest tests.test_site_template
```
