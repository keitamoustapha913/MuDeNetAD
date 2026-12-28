# Which moving pixels belong to the product?

The [shared inventory experiment](SITE_INVENTORY_TOTALS.md) found four moving regions on bottles at seed 42 and two at seed 7. Structural Dice differed by 10.684 points. We kept the same 335 training views, 54 validation views and 330 test photos, changing how we select moving parts and interpret their contents.

## Two sources of error

1. **Motion outside the product.** We averaged the aligned silhouettes of good products. Two extra motion boxes at seed 42 averaged just 0.06% and 2.73% foreground support. All four other boxes across the two runs exceeded 99%. With `--foreground`, a motion box must average more than 50% foreground support before we learn its templates and train the downstream models. A box touching the image edge can still qualify. This assumes a reliable silhouette.
2. **Confusing a frame with its contents.** In one tracked region the largest connected patch of variation between normal variants was a 1,284-pixel border. The enclosed drawing occupied 1,187 pixels. When the drawing changed or turned upside down the detector highlighted the border. With `--motion-interior` we reuse the [relative motion](normal_parts/relative.py) procedure to select the largest enclosed patch for tracked parts. If no such patch exists, the detector retains its original support. A real feature that extends outside the crop could still be lost.

Both decisions use healthy examples without product names or supplied coordinates. The majority rule and the preference for enclosed patches are engineered. Test failures guided the investigation.

## Bottle results

Each pair lists seeds 42 and 7. Dice is pooled over pixels, with false alarms on healthy images included.

| Options added | Logical Dice | Structural Dice | Combined Dice | Logical misses | Structural misses | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 85.285 / 86.894 | 74.405 / 85.089 | 83.917 / 86.679 | 6 / 1 | 10 / 0 | 6 / 7 |
| Foreground | 86.577 / 86.894 | 80.213 / 85.089 | 85.718 / 86.679 | 6 / 1 | 10 / 0 | 4 / 7 |
| Both | 86.758 / 86.894 | 82.267 / 85.089 | 86.157 / 86.679 | 1 / 1 | 2 / 0 | 4 / 7 |

Filtering background motion alone improved the first fit but recovered no missed defects. Selecting the enclosed patch then recovered five logical and eight structural cases. Mean Dice per damaged photo rose from 62.323% to 71.215%. At seed 7 three masks changed slightly, losing 15 logical and two structural overlap pixels. Mean structural Dice slipped from 72.769% to 72.768%.

For reproduction, add each option in turn to the [depth experiment command](SITE_INVENTORY_TOTALS.md#reproduction) and use only the juice bottle directory. We compared a refit on the retained regions with fresh foreground-only training at both seeds. All predicted areas and overlap totals matched. At seed 42 the foreground-only run predicted 1,550 healthy pixels, 3,057,391 logical pixels and 520,054 structural pixels, with 2,748,831 and 407,025 correct defect pixels. Seed 7 retained the original totals.
