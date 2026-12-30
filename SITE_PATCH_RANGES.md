# Can an independent patch alarm find damage across products?

The [compact inventory review](SITE_INVENTORY_DAMAGE.md) left 52 / 60 damaged screw bags with entirely empty predictions. Even perfect outlines on all the other photos could only reach 57.65 / 51.94% structural Dice. We need an alarm that can start from an image alone.

## What the classifier learns

The [patch range experiment](normal_parts/site_patch_ranges.py) uses a 128 by 128 grid. Each location has 12 measurements. We take brightness and two color differences, their local standard deviations, their absolute differences from the local average and the differences between averages over three and nine pixel windows. We also take 36 fixed random linear combinations of those measurements to capture unusual combinations. The projection bank uses seed 42 for both classifier runs.

Healthy photos supply minimum and maximum values for each measurement and projection. At inspection time we ask how far each new observation lies outside the range at its exact position, within a nine by nine neighborhood, and anywhere in the image. At each scale we retain the maximum color deviation, maximum texture deviation, and maximum and mean projection deviations. The wider ranges tolerate more movement. They can also hide damage that resembles another part of a normal photo.

For each source collection the final 48 healthy training photos are excluded from the reference. The [synthetic edits](normal_parts/site_transfer_residual.py) change colors, move a patch within a photo or copy it from another healthy photo. A 32 by 32 crop from each original and each of its three edited variants teaches a convolutional network to recognize changed pixels. The edits can leave pixels visually similar to their original values. We use 240 training updates with four source collections in rotation. We repeat the fits at seeds 42 and 7.

Each target contributes its own healthy reference and calibration images. Its photos do not supply classifier updates in that fold. We repeat the process for all five targets, preserving the same parameters. This evaluates transfer with target reference data. The benchmark informed development and provides no blind test.

## Comparing alarms

The neural models use either exact position alone or all three scales. We average logits over five by five cells. Scores above every healthy validation average start warnings, which spread through connected positive logits. The direct control uses the largest projection deviation from the global range, averages it over the same window and grows through cells above one quarter of its healthy maximum. We also test the union of direct and three-scale neural masks.

Each mask is scored on the working image with nearest-neighbor expansion. Pooled scores include healthy alarms. Mean structural Dice gives equal weight to all 432 damaged photos.

The raw control flagged 46 of 138 healthy pushpin trays. Its strongest healthy validation average on this collection was only about 0.33. The final variant requires the direct score to exceed both the validation maximum and three projection units. Either this stronger evidence or a neural alarm can start the outline, which then grows through positive neural logits. This floor was chosen after examining benchmark behavior. It remains a manual setting.

## Standalone results on all 1,568 photographs

Pairs give seeds 42 and 7. The direct control is deterministic.

| Method | Structural Dice | Mean structural Dice | Structural overlaps out of 432 | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|
| Direct global projection | 4.522% | 6.969% | 89 | 52 |
| Exact position network | 9.596 / 10.110% | 4.714 / 4.695% | 40 / 44 | 4 / 5 |
| Three-scale network | 29.618 / 16.767% | 11.202 / 6.203% | 98 / 74 | 9 / 8 |
| Union of complete masks | 28.963 / 17.038% | 13.388 / 9.844% | 135 / 122 | 59 / 58 |
| Stronger direct evidence with neural growth | 30.201 / 16.637% | 12.872 / 7.933% | 116 / 103 | 10 / 9 |

The additional spatial ranges improve structural Dice against exact positions in both runs. The input width and first layer also change. The final variant recovers 18 / 29 more damaged photos than the three-scale network while adding one healthy alarm per run. It slightly reduces pooled structural Dice in the second run. Logical Dice is 28.798 / 29.886% and combined Dice is 29.068 / 28.110% for this standalone variant.

| Product | Structural Dice with stronger direct evidence | Structural overlaps | Healthy alarms |
|---|---:|---:|---:|
| Juice bottles | 26.045 / 24.087% | 35 / 36 of 94 | 1 / 2 |
| Breakfast boxes | 36.328 / 18.339% | 26 / 16 of 90 | 2 / 2 |
| Screw bags | 24.650 / 19.563% | 15 / 15 of 82 | 2 / 1 |
| Splicing connectors | 16.945 / 13.589% | 18 / 13 of 85 | 2 / 2 |
| Pushpins | 11.793 / 2.390% | 22 / 23 of 81 | 3 / 2 |

## Filling empty inventory predictions

Only bags passed the prerequisite pair discovery. We retained each nonempty [inventory prediction](SITE_INVENTORY_DAMAGE.md) in full. An empty prediction was eligible for a new mask. The choice uses predicted area alone. We compared pixel counts on the same ordered test photos and checked agreement of the reference areas.

| Method on bags | Structural Dice | Mean structural Dice | Structural overlaps | Healthy alarms |
|---|---:|---:|---:|---:|
| Inventory | 7.708 / 8.562% | 10.498 / 7.815% | 24 / 21 | 5 / 5 |
| Fill with three-scale network | 11.112 / 11.402% | 16.555 / 11.592% | 32 / 28 | 6 / 5 |
| Fill with union | 11.565 / 12.089% | 19.111 / 15.387% | 36 / 34 | 7 / 6 |
| Fill with stronger direct evidence and neural growth | 11.219 / 11.662% | 16.541 / 12.241% | 33 / 31 | 7 / 6 |

The unrestricted union works better on bags but produces many healthy alarms across the five collections. The stronger rule retains 89.686 / 84.391% pooled logical and 86.347 / 81.181% pooled combined Dice on bags. Both are slightly lower than the inventory baseline. Empty structural predictions fell from 52 / 60 to 43 / 50. They still contain 71,618 / 78,181 annotated pixels. Even perfect predictions on all currently flagged images with zero healthy alarms would reach only 68.10 / 64.13% structural Dice. The experiment leaves substantial physical damage unrecognized. It does not change the five-product hybrid detector.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the order juice bottles, breakfast boxes, screw bags, splicing connectors and pushpins. Source order affects the training schedule.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_patch_ranges --inventory "${roots[@]}"
python -m unittest tests.test_site_patch_ranges tests.test_site_grid_resolution tests.test_site_transfer_residual tests.test_site_inventory_damage tests.test_site_erased_inventory
```

Omit `--inventory` for the standalone study. The five columns follow the first table. Where available, the inventory report prepends the original inventory column. The four arrays give pooled Dice, mean Dice, overlap count and healthy alarms.

The first four standalone columns were evaluated from disk. A separate classifier fit using cached grids reproduced the three-scale aggregates to displayed precision. The last column and inventory combination used the saved in-memory scores and predictions. The optional combined command has not been rerun end to end.
