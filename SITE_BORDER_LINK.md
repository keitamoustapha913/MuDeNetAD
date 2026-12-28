# Can the inspector learn what connects two parts?

The [shared inventory experiment](SITE_REGION_INVENTORY.md) declined the connector collection. Its material model expects similar appearances to recur at similar positions. The ends move, change size and can be joined in several ways. A better question is whether seeing one end helps predict the other.

## Learning from healthy photos

With `--link`, if the three earlier discovery methods decline, a small neural network learns to distinguish pixels sampled from the whole photo from pixels sampled near its edges. A color that occurs mostly inside the picture receives a high score. We sample every fourth pixel and use a border one sixteenth of the shorter dimension. We clip the positive scores at one and store them in a table with 32 levels per channel. Larger clipping limits of two and four failed the healthy acceptance checks in one start each.

[Reciprocal discovery](RECIPROCAL.md) uses this score to look for two recurring regions. It checks whether each region's appearance helps predict the other on held-out examples. The color table itself sees all healthy training photos. The [bridge model](normal_parts/bridge.py) then learns size groups, typical distances and pairs of connection positions from healthy examples. It rejects a fit if it raises any validation alarm.

The local model missed 14 entire-image annotations. Two showed no large supports. In twelve, both supports had moved inward. We added a check that measures how far the outermost support center extends on each side of the midpoint along the discovered axis. If both distances fall below their respective healthy minima, the warning covers the whole image. A missing side has distance zero. The choice to mark the whole frame is engineered and informed by benchmark errors.

## Separating global and local performance

The two starts use the same 108 logical and 119 healthy connector photos. Pooled Dice includes healthy false positives. The partial column removes all 14 whole-image annotations and keeps all healthy photos. The control replaces only the foreground score with the difference between the largest and smallest color channel.

| Foreground | Seed | Local rules alone, pooled | With global check, pooled | Partial pooled | Mean per logical photo with global check | Overlap | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Channel spread | 42 and 7 | 45.38% | 93.85% | 83.51% | 74.40% | 93/108 | 0/119 |
| Learned border | 42 | 39.36% | 89.89% | 72.74% | 65.95% | 87/108 | 1/119 |
| Learned border | 7 | 42.48% | 91.66% | 77.78% | 68.48% | 89/108 | 0/119 |

All three comparisons gained exactly 14 overlaps from the global check. It left the partial scores unchanged. The learned score enabled discovery but the simpler control localized more faults. Neither model passed 80% mean logical Dice per photo. These experiments measure logical localization only. They leave the complete hybrid detector unchanged.

## Reproduction

```bash
python -m normal_parts.site_border_link_check "$CONNECTORS"
python -m normal_parts.site_border_link_check "$CONNECTORS" --rotate
python -m normal_parts.site_mobile_material_check "$CONNECTORS" "$JUICE" --patterns --presence --link
python -m unittest tests.test_site_border_link tests.test_bridge tests.test_reciprocal tests.test_site_material_codes tests.test_site_mobile_material tests.test_site_region_inventory tests.test_site_correspond_flags
```
