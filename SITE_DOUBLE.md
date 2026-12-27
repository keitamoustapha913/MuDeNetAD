# Where do two loose ends overlap?

On connector 010 the [neural path check](SITE_RETRY.md) helped identify a local displacement. The existing warning still covered only 132 of the 781 marked pixels. Near a crossing, the displacement can be small even while two pieces run side by side.

## Learning the normal width at each position

We reused the discovered supports and measured the colored path between them in 360 normal training and 60 validation photos. A single width limit for the whole path would be 27 pixels. The two abnormal paths reached just 23 and 21 pixels. Wide regions near the supports hid the problem in the middle.

We aligned each path to the typical distance between supports, 220 positions here. Each position stores the largest observed number of colored pixels across the path. At 183 positions the maximum was only 12 pixels. Unknown positions cannot trigger an alarm.

We require a continuous excess at least as long as one typical path width, here 10.47 pixels. We fill between the outer edges of those columns. We replace an existing warning only if this outline overlaps a neural displacement warning. The persistence rule and filling method are hand-designed. The measurements come from healthy photos.

## What changed?

| Logical photo | Prior Dice, seeds 42 / 7 | Updated Dice, both | Marked pixels | Predicted pixels | Overlap |
|---|---:|---:|---:|---:|---:|
| 001 | 14.25% / 79.21% | 94.80% | 929 | 993 | 911 |
| 010 | 28.51% / 28.51% | 94.74% | 781 | 703 | 703 |

Only these two photos changed. Mean logical Dice on connectors rose from 82.99% / 83.53% to 84.35% / 84.29%. Pooled logical Dice barely moved, from 93.81% / 93.81% to 93.83% / 93.82%. The two defects occupy relatively few pixels.

Width alone proposed exactly the same two changes. This experiment provides no evidence of an additional benefit from neural confirmation. In a separate check with the first fitted support detector held fixed, estimating the width limits from just the first 180 training paths gave identical outlines on these two photos and no width warnings on the remaining 240 normal photos. That check only varies the width profile. It is not an independent test of the support detector.

## Reproduction

The first command refits the new stage on all five collections at both seeds. The second merges the archived pixel counts with [the preceding stage](SITE_SPILL.md), checks annotation sizes and measures sensitivity to removing one photo. Earlier stages use saved results. These examples influenced development and still require blind validation.

```sh
python -m normal_parts.site_double_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_double_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
