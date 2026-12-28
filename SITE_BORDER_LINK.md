# Can the inspector learn what connects two parts?

The [shared inventory experiment](SITE_REGION_INVENTORY.md) declined the connector collection. Its material model expects similar appearances to recur at similar positions. The ends move, change size and can be joined in several ways. A better question is whether seeing one end helps predict the other.

## Learning from healthy photos

With `--link`, if the three earlier discovery methods decline, a small neural network learns to distinguish pixels sampled from the whole photo from pixels sampled near its edges. A color that occurs mostly inside the picture receives a high score. We sample every fourth pixel and use a border one sixteenth of the shorter dimension. In the first experiment we clip the positive scores at one and store them in a table with 32 levels per channel. Larger clipping limits of two and four failed the healthy acceptance checks in one start each.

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

## Reducing background responses

Comparisons with the channel spread control showed missed absent spans and doubled spans that were classified as position errors. The learned score included bright, nearly neutral areas. We tested two changes independently. First subtract each pixel's channel mean before training and lookup. Then raise the clipping limit from one to four so moderately positive scores remain distinguishable from strong ones. Otsu thresholding still estimates the cut. Values below show seeds 42 / 7.

| Inputs | Clip | Overlap | Pooled logical Dice | Partial pooled Dice | Mean logical Dice |
|---|---:|---:|---:|---:|---:|
| Original | 1 | 87 / 89 | 89.89 / 91.66% | 72.74 / 77.78% | 65.95 / 68.48% |
| Original | 4 | 91 / declined | 93.24% / declined | 81.86% / declined | 71.93% / declined |
| Centered | 1 | 81 / 81 | 89.57 / 89.56% | 71.03 / 71.01% | 62.15 / 62.11% |
| Centered | 4 | 95 / 95 | 94.01 / 93.98% | 83.99 / 83.90% | 75.64 / 75.54% |

The shared link option now uses centered inputs and a limit of four. It exceeded the channel spread control by two overlaps and 0.48 / 0.39 percentage points of partial pooled Dice, with zero healthy alarms. It missed 13 logical photos per start. Mean Dice on the 94 partial annotations was 72.02 / 71.90%. Nine of 85 physically damaged photos triggered alarms in each run. Those counts say nothing about physical overlap.

We rotated every training, validation and test photo by 90 degrees, refitted and reversed the masks for scoring. The centered model selected the other axis in both runs. It covered 95 / 96 logical photos with 93.73 / 93.82% pooled Dice, 83.29 / 83.56% partial pooled Dice and zero healthy alarms. This tests orientation on the same scenes. It does not establish transfer to a new product.

## Reproduction

```bash
python -m normal_parts.site_border_link_check "$CONNECTORS"
python -m normal_parts.site_border_link_check "$CONNECTORS" --modes centered centered_low border_high
python -m normal_parts.site_border_link_check "$CONNECTORS" --rotate
python -m normal_parts.site_mobile_material_check "$CONNECTORS" "$JUICE" --patterns --presence --link
python -m unittest tests.test_site_border_link tests.test_bridge tests.test_reciprocal tests.test_site_material_codes tests.test_site_mobile_material tests.test_site_region_inventory tests.test_site_correspond_flags
```
