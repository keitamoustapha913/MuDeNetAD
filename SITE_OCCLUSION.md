# Does a nearby ring make a screw look longer?

After the [direction check](SITE_REDIRECT.md), one of 137 logical screw bags still had zero correctly marked pixels in each run. On 098 the network's evidence for a shaft dropped at the tip, then increased over a neighboring ring. Summing that evidence could extend the screw through the ring. On 094 a small warning on another component prevented the earlier direction check from revising the prediction.

## Rechecking the measurement

The optional `--occlusion` check reuses two independently learned inventories. One network locates compact components and another measures elongated parts. The first model supplies centers, expected count and scale. The second supplies the two expected lengths, a tolerance, directions and an endpoint predictor. Neither receives product names or annotated defects.

1. Require the expected number of compact parts and no strong third elongated candidate. Skip an existing warning larger than one compact disk or with at most half its pixels in any one disk. The disk radius is twice the learned compact radius.
2. Realign both shafts with the direction check. If a normal short tip would touch a disk, temporarily replace disk pixels in copies of the aligned views with the median intensity. Run the same neural endpoint predictor again. Keep the original estimate for a shaft that already looked unusually short.
3. Require a shortfall beyond the learned tolerance, a normal long partner and a compact component at the expected short tip. Fit the centerline on the original image, then project the missing interval.
4. Require the same compact component in at least three quarter turns and two supporting views per pixel. Preserve an earlier outline when it overlaps the proposed interval. Expand a new outline by the median distance between network anchors and independent contour estimates on every third healthy training photo. Both runs estimated four pixels.

These decisions are engineered. The views are correlated. An unrelated small defect on a compact part could be overwritten. Inspecting benchmark failures influenced the design.

## Results

| Seed | Logical photo | Earlier overlap | New predicted area | Annotated area | New overlap | Dice |
|---|---|---:|---:|---:|---:|---:|
| 42 | 098 | 0 | 784 | 847 | 700 | 85.84% |
| 7 | 094 | 0 | 1,111 | 887 | 719 | 71.97% |

Only these two rows changed relative to the [previous counts](site_redirect_counts.csv). Without hiding compact parts the review still found 094 but missed 098. On 098, the four realigned estimates of the shorter endpoint changed from 58, 43, 58 and 58 to 44, 43, 44 and 43. The expected short endpoint was 57 with a tolerance of seven. On 094 the realignment already provided the short estimate. Revisiting the disjoint warning made the difference.

Without the uncertainty margin the two new outlines scored 63.45% and 70.43% Dice. We also examined several fixed margins on these examples. The gain on two photos does not establish a general advantage.

| Screw bag metric | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Complete logical misses | 1 / 1 | 0 / 0 |
| Mean logical Dice per photo | 74.77 / 75.96% | 75.39 / 76.49% |
| Pooled logical Dice | 89.106 / 90.346% | 89.111 / 90.352% |
| Healthy alarms out of 122 | 2 / 0 | 2 / 0 |

All 137 logical bags have some overlap at both seeds. This does not imply perfect outlines. The other four products retain their earlier counts. See the [reproduction command](SITE_INVENTORY_TOTALS.md#reproduction).

## Verification scope

The [per-photo counts](site_occlusion_counts.csv) apply the two observed changes from the paired replay to the preceding direction-check counts. The new check alone raised no alarms on 360 healthy training photos and 60 healthy validation photos at either seed. The other four products were not rerun for this comparison. The first fresh seed 42 run stopped after 68 healthy photos. A complete replacement run and the completed seed 7 run reproduced all 682 per-photo rows, including predicted pixels, annotated pixels and overlap.
