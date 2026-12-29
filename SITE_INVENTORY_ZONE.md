# Can the surrounding pixels predict a damaged surface?

After the [translucent patch experiment](SITE_OVERLAY.md), the system still missed 30 and 36 of the 90 damaged breakfast boxes. Several cuts are dark, like the centers of healthy fruit. A color difference alone can flag normal shadows while missing a tear.

## Reusing the discovered components

The optional `--zone` check applies the [earlier neighborhood predictors](SITE_ZONE.md) to the current inventory's own landmarks. It skips any photo that already has a prediction. It needs no new component locations or product names.

Each network sees the eight neighbors of a small patch at three scales. It learns both the expected center color relative to those neighbors and how much the answer can vary. A surprising color matters more when the network expects little variation. We fit four pairs of networks on every other healthy training photo. Each pair gets its own limits from healthy validation peaks at three smoothing widths. Another network learns when a low-confidence component location tends to produce false alarms on healthy training photos.

A trusted pair can trigger a warning. All four pairs then outline that same spot. We keep pixels inside all four outlines. The number of networks, widths and relative outline cutoff are engineering choices.

## What changed?

Each pair shows seeds 42 and 7. Both use the same test photos and fixed starts for the neighborhood networks. The landmark detector changes with the seed.

| Breakfast box metric | Before | After |
|---|---:|---:|
| Complete structural misses out of 90 | 30 / 36 | 25 / 26 |
| Mean structural Dice per damaged photo | 49.46 / 45.40% | 52.28 / 51.23% |
| Pooled structural Dice | 88.265 / 87.415% | 88.325 / 87.564% |
| Healthy alarms out of 102 | 0 / 0 | 1 / 0 |

At seed 42 the detector recovered structural photos 052, 053, 055, 057 and 058. At seed 7 it also recovered 034, 044, 065, 067 and 068. Photo 052 had only 92 correct pixels in a prediction of 150 pixels, giving about 14% Dice. Recovery means some overlap, even when much of the defect remains outside the outline.

Healthy photo 034 triggered a 208-pixel alarm at seed 42. Logical masks stayed unchanged, but that alarm lowered pooled logical Dice from 87.472% to 87.470% because healthy predictions count against it.

## Controls on previously empty predictions

| Scoring and decision rule | New correct localizations | New healthy alarms |
|---|---:|---:|
| Direct center difference with reliability check | 0 / 0 | 0 / 1 |
| Mean learned score without reliability check | 8 / 9 | 7 / 8 |
| Mean learned score with reliability check | 5 / 8 | 1 / 0 |
| Separate warnings with shared outline | 5 / 10 | 1 / 0 |

The direct comparison also marked the wrong area on damaged photo 071 in both runs. These are development comparisons. Looking at benchmark failures influenced the investigation, so the results do not establish performance on unseen products.

## Verification

The [reproduction command](SITE_INVENTORY_TOTALS.md#reproduction) enables this check after the overlay model. The [paired counts](site_inventory_zone_counts.csv) retain existing nonempty predictions from the [previous evaluation](site_overlay_counts.csv). Only empty predictions need fresh inference. Other products retain their previously measured counts.

A separate fit of the landmark detector and neighborhood networks reproduced the changed pixel counts at both seeds. This was a replay of the final stage, not a fresh training run of every earlier stage.
