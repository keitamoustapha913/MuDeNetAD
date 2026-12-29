# When does a group have the wrong mix?

The [previous detector](SITE_HIGHLIGHT.md) missed one of 83 logical breakfast-box defects at seed 7. Photo 055 had the usual number of items but a different mix. The network predicted a nearly one-item departure from the usual count. A weak landmark outside the learned region on a healthy training image had produced an even larger departure. The old calibration accepted it even though the inspection rule would ignore that group.

## Matching calibration to inspection

The optional `--mix-range` check reuses the [assortment network](SITE_ASSORTMENT.md). It considers a group only when the expected number of confident detections lie inside the learned region and there are no other confident detections. It sums the network's probabilities for one of the two learned types and rounds the sum to a whole item. It learns the minimum and maximum across qualifying training and validation photos. No product name, ingredient identity, location or expected count is provided.

At seeds 42 and 7 respectively, 348 and 349 of 351 training groups qualified. All qualifying training groups had count two. At both seeds, 61 validation groups had count two and one had count one. When an otherwise unmarked photo has a complete group outside this range, the check marks the learned region. This is a conservative fallback. It cannot narrow a broad existing warning.

## Comparison on the same images

Restricting calibration to eligible groups while keeping continuous absolute deviations gave limits of 0.94935 and 0.95447. At seed 7 this located 055 but also marked the whole region on healthy boxes 022 and 026 and damaged box 054. The rounded count range avoided those three changes. Seed 42 already localized 055.

Only seed 7 photo 055 changed with the new check. The mask covered 90,752 pixels, including 84,390 of 85,244 annotated pixels. Its Dice was 95.90%. Pooled logical Dice rose from 85.475% to 86.467% and mean logical Dice from 81.24% to 82.39%. Both seeds now have overlap on all 83 logical photos. Structural misses remain 21 and 22 of 90. The improvement concerns a single benchmark photo inspected during development.

## Verification

Fresh training and evaluation at both seeds matched the [paired replay](site_mix_range_counts.csv) on all 550 rows, including predicted pixels, annotated pixels and overlap. Healthy alarms remained one and zero of 102. Use the [shared evaluation command](SITE_INVENTORY_TOTALS.md#reproduction) with the breakfast box directory.
