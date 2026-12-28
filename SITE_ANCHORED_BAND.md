# Keeping the outline attached to an opening

On screw bag 075 the detector found a circular opening at radius 22. Its neural network then made separate decisions about each radius. It started marking material at radius 31 and drew a second narrow ring near the edge of the sampled region. The [previous prediction](SITE_PATCH_MEMORY.md) missed a band next to the opening and marked background farther out.

## Decoding one connected band

Keep the existing neural model trained by stretching profiles of healthy components. Starting at the opening found by gradient voting, accumulate its predicted log odds as the radius grows. Choose the endpoint with the highest positive cumulative score. A positive sum means that the band scores better than an empty mask under the independent per-radius likelihood. If no endpoint improves on an empty band, retain the previous warning. Both runs now select radii 22 through 59 on 075.

This explicitly assumes one continuous band. Multiple concentric components or an inaccurate opening estimate can violate that assumption. No product coordinates enter the decoder.

## Testing profiles separately

For each seed we took 240 profiles from the 60 healthy validation photos and stretched them to random inner radii and widths. The low-contrast test scales brightness by 0.3 and adds a ramp rising from 0 to 35 intensity units. The noisy starting radius differs from the simulated radius by a uniformly sampled integer from −2 to 2. Numbers below are mean Dice on one-dimensional profiles. These simulations supply the start and do not test opening detection.

| Profiles | Independent decisions | Exact start | Noisy start |
|---|---:|---:|---:|
| Original contrast | 94.66 / 94.59% | 98.23 / 98.47% | 95.20 / 95.44% |
| Low contrast | 73.12 / 75.33% | 90.28 / 92.01% | 88.34 / 87.91% |

Reproduce with `python -m normal_parts.site_band_check "$BAGS"`. Training and simulation both stretch healthy profiles, so these checks measure robustness to the simulated conditions.

## Real photos

| Metric | Independent decisions | Connected band |
|---|---:|---:|
| Pooled structural Dice | 75.391 / 76.537% | 76.556 / 77.417% |
| Mean structural Dice per damaged photo | 66.564 / 67.078% | 66.784 / 67.246% |
| Structural misses | 8 / 8 | 8 / 8 |
| Combined Dice | 88.721 / 89.995% | 88.747 / 90.012% |

We refitted the opening network and compared all 341 bags per seed on the existing upstream models. Only 075 changed. Both runs now cover 8,755 of 9,439 annotated pixels, up from 7,279. The new warning contains 9,676 pixels. Later checks preserved the revised mask. Logical and healthy predictions were unchanged.

Run the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags omitting `--wave-mode wave_conditional`, with `--faint-opening learned` and `--faint-opening anchored`. The real-photo gain comes from one example that motivated the change. This is a retrospective benchmark comparison.
