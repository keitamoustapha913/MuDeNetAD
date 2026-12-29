# When does a screw-length warning hide a missing part?

On logical bag 066, both fits found three compact parts where they expected four. At seed 42 the length review replaced the broad missing-part prediction with a 372-pixel warning by a screw tip. Only 181 pixels overlapped the 132,315-pixel annotation. This counted as a hit but scored 0.27% Dice.

The optional `--deficit-review` reuses the [learned component groups](SITE_SURPLUS_TYPE.md). It checks that a count deficit produced the original broad warning and that the competing length mask is still the final prediction. This preserves later corrections for physical damage. It requires the same component counts in all four quarter turns, with exactly one item missing and no surplus. It then restores the free area predicted by the existing occupancy network.

The [paired replay](site_deficit_review_counts.csv) changed one photo at seed 42. It predicted 124,176 pixels with 117,178 correct, scoring 91.37% on 066. Pooled bag logical Dice rose from 89.535% to 90.447%. Seed 7 already scored 92.02% on this photo. No healthy or structural mask changed. This experiment used the previous predictions and reran the competing checks on count deficits.

## What does rotation agreement establish?

On each of 60 healthy validation photos we erased one detected component using a circular inpainting mask with radius half the learned crop width. We cycled through the four ranked detections. The expected missing type came from the original component encoder. We checked the count evidence separately from the length conflict.

| Check | Seed 42 | Seed 7 |
|---|---:|---:|
| Expected type counts after removal, original orientation | 58/60 | 58/60 |
| Expected type counts after removal, all orientations | 57/60 | 57/60 |
| Healthy undercounts, original orientation | 0/60 | 1/60 |
| Healthy undercounts, all orientations | 0/60 | 1/60 |

The rotation condition lost one simulated detection per run and did not eliminate the healthy undercount. The extra agreement requirement is conservative and its benefit is unproven. This is a retrospective correction prompted by one real failure. See the [reproduction command](SITE_INVENTORY_TOTALS.md#reproduction).
