# When the nearest socket is too far away

After [checking aligned housings](SITE_PART_DETAIL.md), the shared detector still missed seven and six damaged connectors. Six misses in common involved the wire. The optional `--span-detail` check runs on empty masks from the paired support model. It uses the learned foreground response for both the supports and the wire.

## Three failures with different causes

**Displaced attachment.** The original correspondence check assigned the nearest socket on each side. In 025 and 030 the assignments agreed even though one end lay outside the housing. We use the existing neural color classifier to select the expected family of attachment positions. The largest distance to the nearest learned site on healthy training and validation photos was 11 pixels. We require more than 1.5 times that distance. The displaced ends were about 24–29 pixels away.

We trace the observed material near the displaced end and also mark the expected approach and empty contact. This is an engineered approximation using learned spacing and thickness. The [earlier detached outline](normal_parts/site_attachment.py) on the same measurements produced 71.62 / 72.42% Dice on 025 and 73.32 / 73.32% on 030. The revised outlines reached 80.40 / 77.95% and 88.49 / 87.62%.

**Small cuts.** We adapted the [cross-section experiment](SITE_CROSS_SECTION.md) to the current learned foreground response. We follow the wire and predict how much color variation belongs between two neighboring parts of its cross section. We average a direct estimate and a neural prediction after dividing each score by its healthy maximum for the discovered color group. The warning threshold is 1.05. This found 001, 004 and 011.

The network alone missed 001 at that threshold. Direct comparison alone found all three and produced 32 correct pixels out of 38 predicted on 001, versus 28 out of 29 for the combination. Direct Dice was 77.11% compared with 75.68% for the combination. The other two counts were unchanged. These examples do not establish an advantage for the neural predictor.

**Color change.** On 040 a strongly colored region changed hue along the wire. Its color spread remained plausible. We subtract the average across color channels at each pixel and measure the remaining color perpendicular to the usual color direction of the strip. This discounts brightness and saturation variation. The local peak exceeded 2.4 times the corresponding healthy maximum. We require 1.5 times that maximum and follow connected pixels above 30% of the peak.

## Fresh connector runs

We compared all 312 test photos per seed with the previous checkpoint. Only the six previously empty structural masks below changed. The [per-photo counts](site_span_detail_counts.csv) include healthy and logical cases. Each pair shows seeds 42 and 7.

| Structural photo | Annotated pixels | Predicted pixels | Overlap pixels |
|---|---:|---:|---:|
| 001 | 45 | 29 / 29 | 28 / 28 |
| 004 | 53 | 68 / 70 | 40 / 40 |
| 011 | 125 | 74 / 74 | 72 / 72 |
| 025 | 2,249 | 2,306 / 2,287 | 1,831 / 1,768 |
| 030 | 2,741 | 2,523 / 2,475 | 2,329 / 2,285 |
| 040 | 247 | 234 / 229 | 215 / 210 |

| Connector measure | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Structural misses out of 85 | 7 → 1 | 6 → 0 |
| Mean structural Dice per photo | 61.52 → 67.08% | 62.08 → 67.57% |
| Pooled structural Dice | 86.641 → 87.538% | 86.330 → 87.194% |
| Healthy alarms out of 119 | 0 → 0 | 0 → 0 |

Zero complete misses means each damaged photo has some overlap. It does not imply perfect outlines. The remaining seed 42 miss, 019, affects a transparent housing. At seed 7 the earlier housing detector marked both ends and only partly matched the damaged one. Swapping the two classifier seeds while retaining the discovered crops lost that overlap in both crossed runs. Its localization is fragile.

The other products retain the preceding results. We used benchmark feedback to choose the checks, cutoffs and drawing rules. This experiment extends the hybrid detector. Generalization to unseen products and automatic discovery of these decision rules remain open.

Run the [shared evaluation](SITE_INVENTORY_TOTALS.md#reproduction) on the connector directory with and without `--span-detail` to reproduce the comparison.
