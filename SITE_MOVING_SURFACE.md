# Inspect the moving component inside a material region

Most of the remaining breakfast box misses after the [texture experiment](SITE_TEXTURE_LOSS.md) were on individual fruit. A fixed place can show a stem, intact skin or the bottom of the tray in different photos. Three earlier experiments on moving components supplied complementary checks. We transferred them to the shared inventory model.

## How the check works

Within the material inventory route, fit a [two-mode appearance model](SITE_EXPOSURE.md) to healthy training images. The model learns where a darker object and a lighter background repeatedly alternate. Estimate the component scale and locate centers using the distance from the visible object boundary. The fitted radius was 64 pixels at both seeds. No center coordinates are supplied.

For photos without an existing warning, use the first nonempty neural output from these checks.

1. [Two dark spots](SITE_INTERIOR.md) predicts the usual strength of the second spot given the first and surrounding appearance.
2. [Curved marks](SITE_CURVED.md) learns to recognize artificial darkened regions on healthy crops.
3. [Narrow cuts](SITE_FURROW.md) predicts the normal contrast of a dark line from the surface on either side.

In the first replay the curved mark model highlighted a normal stem in damaged photo 056 at seed 42 and raised an alarm on healthy photo 044 at seed 7. Their scores reached 1.057 and 1.023 times the healthy maximum. The correctly localized mark on 069 reached 1.20 at both seeds. We chose a 10% margin after seeing these examples. This is a retrospective decision and needs independent evaluation.

## Paired replay

| Photo | Seed | Check | Predicted | Annotated | Overlap |
|---|---:|---|---:|---:|---:|
| 062 | 42 | Narrow cut | 1,919 | 3,699 | 1,757 |
| 065 | 42 | Narrow cut | 685 | 746 | 573 |
| 069 | 42 | Curved mark | 970 | 1,191 | 946 |
| 069 | 7 | Curved mark | 961 | 1,191 | 895 |
| 071 | Both | Two spots | 855 | 550 | 461 |

The [per-photo results](site_moving_surface_counts.csv) retain earlier nonempty masks, including 062 and 065 at seed 7. No logical or healthy counts changed. Complete structural misses fell from 18 per seed to 14 and 16 of 90. Mean structural Dice increased from 58.73 / 57.98% to 62.02 / 59.63%. The underlying models still use designed shape assumptions and thresholds. Add `--moving-surface` to the [shared command](SITE_INVENTORY_TOTALS.md#reproduction) to enable the check.

A fresh end-to-end run through this stage, before the oriented mark and dark fraction extensions, reproduced all 550 per-photo records across both seeds.
