# Which regions lost their usual contents?

The [local variant model](SITE_FOCUS.md) left breakfast boxes with the largest aggregate logical pixel error. In examples 025 through 032, the earlier detector found every marked pixel but also highlighted roughly 46,000 to 55,000 extra pixels per image. When an entire compartment was empty, the detector needed to highlight more than one material region.

## Learning a material score

We use the same [patch location models](SITE_MIX.md) and [region intersections](SITE_PRESENCE.md) for all collections. Their training images contain only normal products. Two neural networks trained from different initial weights discover candidate regions. The shared intersections yield six regions on boxes, eight on bottles, six on pins, four on bags and seven on connectors. Some regions describe the tray or background. The networks have no ingredient names or supplied compartment boundaries.

Each patch receives the index of its region as a training label. Index zero covers patches outside all selected regions. A separate classifier learns to predict this label from color and texture at two scales without seeing the patch coordinates. On a new photo we average each region's predicted probability over its own locations. We measure the drop from the normal validation median in units of the distance from that median to the validation minimum, with a floor of 0.01.

## Comparing outlines

A relative rule includes regions scoring at least half as high as the strongest drop in the photo. We also test three quarters and the single strongest score. This comparison can omit a missing material when another missing material varies less on normal photos. In one empty compartment the two drops were 9.6 and 26.6 for start 42. A half-peak cutoff retained only the second.

The independent rule selects each region whose drop exceeds three times its reference distance and 15% of its median. Both starts must select at least one common region for a warning. Each start supplies its own outline using all regions it selected. We compare covering those regions in full with covering only patches whose five by five neighborhood averages less than half the normal region median. The neighborhood excludes positions outside the region. All proposals grow by one grid cell. Empty proposals retain the previous prediction. We inspected benchmark errors when choosing these comparisons, so results are retrospective.

## Results and choice of outline

The local outline improved logical Dice most, but it missed much of the marked area when two materials were mixed throughout one compartment. In damaged example 075 it covered 45,400 of 108,224 annotated pixels. The full outline covered about 62,000 additional marked pixels.

We therefore tested an adaptive rule. Use full regions when the selected start flags multiple regions or a region exceeds ten reference distances in both starts. Otherwise use the local outline. Because the membership score assumes a consistent normal appearance, we also checked the earlier normal histogram grouping. We preserve previous predictions when that procedure finds multiple appearance groups. Applying local outlines indiscriminately had lowered bottle logical Dice from 70.06% / 70.21% to 67.81% / 67.75%. This guard and the numeric thresholds were chosen using development results. They are engineered decisions.

| Breakfast box comparison | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous | 63.92 / 64.00 | 58.62 / 58.09 | 63.63 / 63.55 |
| Half of highest drop, alarm above three | 67.79 / 66.72 | 64.36 / 65.32 | 67.97 / 67.33 |
| Independent full regions | 72.13 / 71.70 | 67.55 / 66.88 | 72.06 / 71.53 |
| Independent local patches | 75.16 / 74.64 | 56.47 / 55.57 | 71.87 / 71.18 |
| Adaptive | 74.52 / 73.97 | 67.23 / 66.40 | 73.80 / 73.13 |

Values give starts 42 and 7. Both use a shared alarm decision. In example 025 the first run reduced the prediction from 114,782 to 73,572 pixels, retaining 70,066 of 71,598 marked pixels. On boxes the adaptive rule raised mean logical Dice per image from 56.77% / 56.47% to 65.69% / 65.18%. Logical misses fell from 13 to 11. Structural misses remained at 67 / 64 of 90. The mean structural scores of 18.60% / 20.21% show that a large pooled improvement still leaves most individual defects poorly localized.

Across five collections the adaptive rule changed only breakfast boxes. Pooled logical Dice rose from 76.92% / 76.86% to 79.53% / 79.37%, structural Dice from 50.66% / 52.28% to 55.69% / 57.13%, and combined Dice from 74.47% / 74.61% to 77.24% / 77.28%. No additional good photos triggered alarms. These are experimental results. The stronger standalone detector remains unchanged.

## Reproduction

Run `python -m normal_parts.site_density_check` with the five product directories and then `python -m normal_parts.site_density_results`. The latter compares archived scores and areas. To apply the learned stage to new images use `normal_parts.site_density.inspect` with normal training and validation images, query photos, incoming masks and start 42 or 7.

An independent live refit with empty prior masks reproduced all 275 box decisions and all 57 proposed overlap and area counts at start 42 for both the local and adaptive methods. This verifies the new stage separately from earlier masks.
