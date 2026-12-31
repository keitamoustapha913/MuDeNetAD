# Distinguishing scattered color from a connected remnant

The [remnant review](MATERIAL_ABSENCE.md) lost sensitivity on artificial pushpin removals. At seed 42 it recognized only 45 of 69 completely emptied regions. Two observations suggested a cause.

* Training drew background pixels only from the low-color side of the initial segmentation. Validation sampled everything outside the retained regions. On the pushpin grid that meant 3,894 possible training locations versus 5,029 in the control. Small colorful components remained in the latter pool.
* A high local average can come from either scattered bright pixels or a coherent piece of material. The old summary did not distinguish how many neighbors shared the color.

The [optional reviewer](absence_neighbors.py) trains with every location outside the discovered large regions. It sorts each 3 by 3 neighborhood by color strength. The strongest value can be large because of a single pixel. A large weakest value requires all nine pixels to have strong color. The classifier learns weights for these ranks pooled over the strongest 1% and 10% of locations, alongside the previous features. We retain the monotone logistic model. It learns the cutoff through its bias. It receives no product names or supplied locations.

## Isolating the changes

Both changes were switched independently with the same optimizer schedule. The table counts complete synthetic removals detected out of 69 pushpin controls. The original remnant model used a different training schedule and is reported separately below.

| Training background | Local ranks | Seed 42 | Seed 7 |
|---|---|---:|---:|
| Original | Off | 48 | 54 |
| Original | On | 61 | 62 |
| Expanded | Off | 62 | 63 |
| Expanded | On | 66 | 66 |

The expanded background also increased incorrect absence calls on pushpins with one eighth retained in columns from 13 to 17 at seed 42 and from 15 to 17 at seed 7. Adding local ranks left those counts unchanged. With material retained in rows, the new model made 6 and 8 such calls compared with 10 and 10 for the original remnant review.

## Validation controls across all eligible regions

We checked 307 region and image pairs per seed and condition. This includes 124 breakfast regions, 54 bottle regions, 60 bag regions and 69 pushpin regions. No connector region qualified. The row test uses another random background draw and another direction. It changes both factors, so a difference between the two controls cannot be attributed to direction alone.

| Retained strip | Seed | Empty detected before | Empty detected after | Incorrect absence at 12.5% before | Incorrect absence at 12.5% after |
|---|---:|---:|---:|---:|---:|
| Columns | 42 | 283 | 304 | 33 | 25 |
| Columns | 7 | 294 | 304 | 34 | 25 |
| Rows | 42 | 293 | 304 | 21 | 6 |
| Rows | 7 | 301 | 304 | 21 | 8 |

Neither model raised an absence warning at 25%, 50% or 100% retention in these tests. The controls alter color fields from calibration photographs and sample background pixels independently. They do not measure performance on real pushpin defects.

The five-product area screen retained only breakfast logical photographs 065 and 067 at each seed. The new reviewer reproduced the earlier [vacancy refit counts](MATERIAL_ABSENCE.md) on both photographs. No additional gain on real benchmark defects has been demonstrated. The optional evaluator still needs full end-to-end verification.

## Reproduction

Use the paths from [the inventory setup](LIVE_INVENTORY.md).

```bash
for mode in --remnants --neighbors
do
    python -B -m material_absence_controls "$mode" "${roots[@]}"
    python -B -m material_absence_controls "$mode" --rows "${roots[@]}"
done
python -B -m material_absence_check --neighbors --refit "${roots[@]}"
python -B -m material_absence --neighbors 42 "${roots[@]}"
```

For the isolated comparison, pass each combination of `local` and `full_background` to `NeighborReview.fit(train, valid, seed, local=..., full_background=...)`, then call `material_absence_controls.controls(model, valid)`.
