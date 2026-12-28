# How much support does a warning need?

The [color experiment](SITE_REMNANT.md) reduced missed physical defects but increased alarms on good products. Pushpin trays also had only 2.25% pooled logical Dice at seed 42. We investigated two causes separately.

## Color warnings on healthy trays

We measured connected regions in the color prediction before adding other warnings. Among 138 good test trays, 24 and 19 raised a color alarm for seeds 42 and 7. The median largest connected region on those trays was 3.5 and 3 pixels. The maximum was 14 and 8 pixels. The largest region on a typical flagged damaged tray was 17 and 15 pixels. Some real damage could therefore be lost by removing tiny regions.

We kept eight-connected regions covering at least 25 pixels, the area of one 5 by 5 scoring window. The pixels can form any shape. This is a manually chosen rule informed by the development benchmark.

## What occupies each recurring position?

The [inventory check](SITE_CORRESPOND.md) already distinguishes mobile and stationary arrangements. When centers were stable, that detector fell back to the shared grid. A pin can move inside its compartment, so a change at an individual grid cell tells us little about the number of pins.

We now reuse those centers for the [neural occupancy model](SITE_ROUTE.md). The first network learns to select pixels that change as items move, while keeping their total amount consistent in each compartment. A second network learns to distinguish zero, one and two typical amounts. The model qualifies only if every site has a predicted count of one on at least 95% of healthy validation photos. No product name enters that decision.

We compare keeping the grid, replacing it only on a count warning, and always using occupancy wherever this model qualifies. Each option retains the filtered color warnings. Products without a validated stationary layout keep the previous grid or mobile inventory prediction.

## Reproduction

Use the five directories from [the previous experiment](SITE_REMNANT.md#reproduction).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.site_correspond_gate_check \
  "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --layout
```

## Does the structure itself look intact?

Add `--erase` for the full comparison. Only pushpins qualified for stationary occupancy. On qualified layouts the [existing neural erasure detector](normal_parts/stationary.py) learns from healthy photos and copies with part of the image covered. It compares a photo to an aligned median reference, learning where persistent material has disappeared. Healthy validation photos and synthetic edits must separate before this check can contribute. Its pixels are added to the occupancy and filtered color masks. This approach requires no divider coordinates, orientations or spacing.

### Pushpin results

Each pair gives seeds 42 and 7. A miss means the prediction had zero overlap with the annotation.

| Method | Logical Dice (%) | Mean logical Dice per photo (%) | Logical misses of 91 | Structural Dice (%) | Healthy alarms of 138 |
|---|---:|---:|---:|---:|---:|
| Filtered color with grid | 2.25 / 1.37 | 4.01 / 2.73 | 74 / 78 | 9.65 / 8.39 | 10 / 8 |
| Use occupancy on count warnings | 90.04 / 89.58 | 78.08 / 77.60 | 3 / 3 | 16.71 / 14.97 | 10 / 8 |
| Always use validated occupancy | 91.69 / 91.69 | 75.37 / 75.39 | 13 / 13 | 43.56 / 43.63 | 1 / 1 |
| Add learned erasure masks | 91.97 / 91.98 | 87.47 / 87.58 | 0 / 0 | 43.56 / 43.63 | 1 / 1 |

A separate fit on the 310 tray images tested giving the erasure prediction priority and taking the union. Both produced identical aggregate metrics. The erasure check recovered the 13 logical misses. Physical defects remain difficult, with 48 of 81 still missed in both runs. Earlier work with a [separator-specific model](SITE_ROUTE.md) reached similar logical results on these photos.

### Across five products

| Method | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 561 | Structural misses of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Prior color model | 52.17 / 52.50 | 32.26 / 30.21 | 50.16 / 50.04 | 316 / 320 | 294 / 292 | 62 / 51 |
| Filtered color | 52.17 / 52.50 | 32.26 / 30.21 | 50.16 / 50.04 | 322 / 323 | 298 / 298 | 33 / 31 |
| Override grid on count warnings | 59.82 / 60.28 | 32.53 / 30.52 | 57.10 / 57.12 | 251 / 248 | 289 / 288 | 33 / 31 |
| Always use validated occupancy | 59.93 / 60.43 | 33.30 / 31.40 | 57.30 / 57.39 | 261 / 258 | 290 / 290 | 24 / 24 |
| Add learned erasure masks | 59.98 / 60.48 | 33.30 / 31.40 | 57.35 / 57.43 | 248 / 245 | 290 / 290 | 24 / 24 |

Filtering alone increased complete physical misses by four and six. Although the final totals improved, some small defects may still be suppressed. The full run reproduced all 279 printed control metric rows from the layout run. Erasure changed only the tray results. The stronger hybrid results are unchanged. The earlier [site route](SITE_ROUTE.md) still has better five-product logical Dice, including a separate length model for mobile objects. This experiment retains the learned unordered matching branch and concentrates on reducing its dependence on explicit geometry.

## Does the model rediscover a rotated layout?

Run `python -m normal_parts.site_stationary_rotate "$PINS"`. The diagnostic rotates all resized tray photos 90 degrees counterclockwise, repeats discovery and fitting, then rotates the predictions back before comparing them to the original annotations. The original centers are used only to score rediscovery. All 15 centers matched the transformed locations with zero displacement in the resized images.

| Rotated fit with erasure | Logical Dice (%) | Mean logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses | Structural misses | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seed 42 | 91.97 | 87.52 | 43.99 | 91.27 | 0 | 48 | 1 |
| Seed 7 | 91.98 | 87.59 | 45.20 | 91.30 | 0 | 47 | 1 |

The logical result survives retraining on this rotated collection. Physical performance changes with orientation. These checks reuse development photos and do not measure transfer to unseen products or a camera shift after training.
