# Learning how much material belongs at a recurring position

The [center network](SITE_CENTER_FIELD.md) found the recurring positions on healthy trays. Its count check overlapped only 7 / 6 of 91 logical defects. A tray compartment can still have a recognizable center when its contents are missing or duplicated.

## Training signal

We keep the same healthy center discovery and partition each photograph by its nearest recurring center. Only pushpins qualified as stationary across the five training collections. The four mobile centers in bags and the three collections without a separated population receive no predictions from this check.

We ask a small neural network to assign a positive weight to each of 512 quantized colors. Summing the pixel weights in a compartment gives a measurement of how much material it contains. The network receives two objectives.

1. The amount measured at each site should be consistent across normal photos. We penalize the squared deviation of each measurement divided by its site average from one.
2. Material that moves around should be less visible in a median photograph. We penalize the squared response on the median of every eighth training photograph divided by the same site average.

We train for 400 batches of 24 healthy images. The network learns the color weights without examples of missing or extra parts, named colors or foreground labels. The median background assumption can fail for stationary contents. The network sees color alone, so it cannot distinguish two materials with identical colors and different shapes.

## Outlines and controls

We divide each measurement by the median training value at that site. Below half the typical amount we mark the site within the existing spacing boundary. Above one and a half times the typical amount we mark pixels in the site using the highest-weight colors that account for 95% of the training response. These cutoffs, the site discovery algorithm and the outline rules remain manually specified.

The previous isolated classifier is the default `site_set.Occupancy` with the same centers. It trains on individual pixels that differ from a background. The following comparison concerns standalone checks. The full detector also inspects dividers and physical damage.

| Method | Healthy alarms / 138 | Structural alarms / 81 | Logical hits / 91 | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| Previous isolated classifier | 51 / 44 | 80 / 79 | 59 / 53 | 36.66 / 32.00% | 46.91 / 40.77% |
| Consistency alone | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0% | 0 / 0% |
| Median suppression alone | 138 / 138 | 81 / 81 | 79 / 79 | 56.41 / 53.11% | 74.83 / 71.41% |
| Both objectives | 0 / 0 | 14 / 14 | 78 / 78 | 73.73 / 74.41% | 91.53 / 91.72% |

Pairs give seeds 42 / 7. A hit requires some overlap. Pooled Dice includes healthy false positives. Mean Dice averages over the 91 logical photos. Structural alarms count nonempty masks on physically damaged trays. They do not measure correct localization of that damage.

Consistency alone learned nearly uniform weights. With equal weight per pixel the area of each site is constant, whatever it contains. Suppression alone responded to rare colors even in healthy trays. Both objectives together eliminated healthy alarms here. The 13 missed logical photos had close to ordinary measured amounts at every site. In run 42 every ratio on those photos fell between 0.83 and 1.12. We need a separate signal for changes to the site boundaries themselves.

A fresh five-collection run reproduced the interactive results to the displayed precision. These are retrospective experiments. The hybrid detector's benchmark scores remain unchanged.

## Reproduction

```bash
python -m normal_parts.site_stable_mass_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m unittest tests.test_site_stable_mass tests.test_site_center_field tests.test_site_correspond tests.test_site_correspond_flags
```
