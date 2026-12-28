# Finding a small patch of damaged produce

The [five-product replay](SITE_DIRECTION.md) missed 26 and 31 of 90 damaged breakfast boxes. Several misses were small, dark marks that resembled ordinary fruit stems or shadows. We investigated whether artificial surface damage on healthy examples could teach a network to distinguish them.

## Training and calibration

The existing [inventory model](SITE_ASSORTMENT.md) discovers a region containing repeated movable items. We use its mask and characteristic radius, without passing a product name or fruit coordinates. Only breakfast boxes used this model in the replay.

We sampled 1,536 crops from the 351 healthy training photos. A quarter remained intact. The others received an irregular mark with varying color, brightness, texture and sometimes a bright rim. A convolutional network predicts the edited pixels from color and differences from local averages. It processes crops at half resolution.

The network sometimes responded strongly to natural color transitions. We measured how common each color was inside the learned region on every third healthy training photo. We also measured how strongly brightness varied along the weaker of two local gradient directions. This gives a rough patch more weight than a single smooth edge. Dividing by the square root of one plus the color count favors uncommon colors.

For each of 62 healthy validation photos we measured three smoothed maps. These were the neural probability, the color-weighted texture and their pixelwise product. The smoothing width came from the learned radius and was 31 pixels here. Each map must exceed its own validation maximum to trigger a warning. We outline the connected region around its peak above half the peak value.

For the final prediction we also require the texture score at the joint peak to exceed the median healthy texture maximum. We only examine previously empty masks. Crop geometry, synthetic marks, feature choices and decision rules are engineered. Test failures informed these decisions. The network and calibration used healthy examples only.

## Breakfast-box replay

Each pair lists seeds 42 and 7. Pooled scores include healthy alarms.

| Method | Structural Dice (%) | Mean per damaged box (%) | Misses out of 90 | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 86.20 / 85.82 | 48.46 / 45.61 | 26 / 31 | 6 / 5 |
| Neural probability alone | 86.14 / 85.82 | 48.46 / 46.48 | 26 / 30 | 8 / 5 |
| Color-weighted texture alone | 86.20 / 85.82 | 48.46 / 45.61 | 26 / 31 | 6 / 5 |
| Joint score | 86.22 / 85.79 | 49.23 / 46.89 | 25 / 29 | 6 / 7 |
| Require texture at the peak | **86.22 / 85.85** | **49.23 / 46.45** | **25 / 30** | **6 / 5** |

Only photo 064 changed in the final comparison. It went from an empty mask to 69.71% and 75.51% Dice. In seed 7 the texture requirement prevented two extra healthy alarms and an incorrect localization on 033. It also discarded a useful prediction on 053 with 39.42% Dice. That tradeoff lowered mean Dice relative to the joint score in that seed.

Refitting the network reproduced its weights in both runs. The four outputs from the integrated component matched the separate calculation on every previously empty box mask (127 and 134). An additional fit with seed 13 held the upstream seed 42 region and predictions fixed. It also changed only 064, with 73.26% Dice. We carried forward the counts for nonempty masks and the other four products. The fresh five-product run through the direction check predates this stage. One recovery is weak evidence for transfer to new photos.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --scar
python -m unittest tests.test_site_scar
```

Compare `direction_extent`, `scar_neural`, `scar_detail`, `scar_joint` and `scar_supported`.
