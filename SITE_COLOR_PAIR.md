# Does a small patch belong with its surroundings?

A small red mark on bottle 009 looked different from the smooth surface around it. The [edge experiment](SITE_EDGE_PROFILE.md) could not outline it. A useful region can have a curved or irregular boundary with no long straight edge.

## Learning from healthy photographs

The same procedure runs on each collection. At quarter resolution we compare a central patch with a square ring around it. We look at three sizes and keep up to 48 local peaks at each size. A larger color change and a quieter background make a peak stronger. The procedure takes no product name or component coordinates.

For each peak we measure how far its center and ring colors are from the three nearest healthy examples. A neural network also sees texture, location and scale. During training we shuffle central colors among healthy examples and teach the network to distinguish shuffled combinations from the original observations.

The neural score weights the distance by the square root of the network's probability of a shuffled combination. This training probability does not estimate the chance of an actual defect. We compare the result with a separate distance-only control.

Training photos are split into five groups. For each group we measure distances to the other four groups, so no patch can use its own photo as a neighbor. The network sees all healthy training photos. Validation photos use the complete training collection as neighbors. Each method uses its own highest healthy score across both splits as the limit. Using validation photos alone produced extra warnings on healthy bottles.

If an earlier stage already marked a region, we keep it. Otherwise we inspect the strongest peak above the limit. We keep connected pixels closer in color to its center than to its surroundings within a bounded neighborhood. The sampling scales, peak selection, weighting and outline rule are engineered.

## Five-product replay

We refit this stage using healthy training and validation photos and checked every previously blank prediction in both runs. Earlier nonempty predictions were carried forward from the [paired edge replay](SITE_THREAD_CONFIDENCE.md). Each pair below gives seeds 42 and 7.

| Measure | Previous | Distance alone | Neural weighting |
|---|---:|---:|---:|
| Bottle 009 Dice (%) | 0 / 0 | 93.56 / 93.56 | 93.56 / 93.56 |
| Completely missed damaged bottles | 4 / 4 | 3 / 3 | 3 / 3 |
| Healthy pushpin warnings | 0 / 0 | 1 / 1 | 0 / 0 |
| Pushpin structural Dice (%) | 85.33 / 85.22 | 84.83 / 84.73 | 85.33 / 85.22 |
| All physical misses out of 432 | 34 / 36 | 33 / 35 | 33 / 35 |

Both methods marked 335 pixels on bottle 009. Of these, 334 overlapped the 379 annotated pixels. The distance-only check also marked 379 pixels on healthy pushpin tray 103. Its score of 22.09 exceeded the healthy limit of 20.92. Neural weighting reduced its scores to 3.77 and 4.28 against limits of 15.00 and 17.29. The recovered bottle scored 50.74 and 49.51 against limits of 49.43 and 44.94.

No other per-photo counts changed. Mean structural Dice per damaged bottle rose from 74.11% and 74.17% to 75.11% and 75.17%. All 15 pooled targets still pass with neural weighting. The gain rests on one real defect and the comparison on one healthy tray. We used test failures to guide this retrospective experiment. Independent evaluation is still needed.

## Sensitivity to initialization

We refit only this stage with seed 13 and checked all healthy test photos and every photo left blank in either main replay. It added no warnings and missed bottle 009. A further diagnostic compared the peak on 009 to the training-fold maximum with seeds 23 and 37. Seed 23 fell below that threshold and seed 37 exceeded it. Those two comparisons omit the validation maximum and are not full replays. Reducing the exponent on the neural weight from 0.5 to 0.25 or 0.1 did not reverse the missed cases. We kept the original score and report this gain as sensitive to initialization.

## Reproduction

Run the following commands with the five product directories in the order shown. Compare the output records named `pair_union`, `color_pair_distance` and `color_pair`.

```bash
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --color-pair
python -m unittest tests.test_site_color_pair
```
