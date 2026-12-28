# What if a familiar part appears at an unfamiliar size?

After [recovering an overlooked fragment](SITE_ARC_GAP.md#looking-beyond-the-original-candidates), three of the four largest remaining complete misses contained oversized parts with openings. The original search concentrated on one size. We tested whether the radial structure learned from healthy parts is also useful at larger sizes.

## Detection and outline controls

At 17 scales from 1.5 through 3.5 times the learned radii, vote for centers along image gradients. Keep the highest peak in the learned support. Require more than 1.5 times the highest peak on healthy validation images. In an exploratory scan, using the validation maximum without a margin would also have flagged five healthy images and four logical images at seed 42. The margin was chosen after seeing those results. All proposals use the same search.

From the selected center sample 128 directions and take the median brightness at each distance. Compare two ways of outlining the unfamiliar part.

* **Direct** uses Otsu's threshold to select bright radii.
* **Learned** stretches healthy profiles by varying the inner radius and band width independently. A one-dimensional convolutional network learns which radii fall between the two synthetic boundaries. It receives standardized intensities and predicts each radius separately.

Project the selected distances into the image. A nonempty mask replaces the previous prediction. Both methods assume approximate rotational symmetry and one dominant fault. This can hide other defects. The scale range, gradient voting, margin and projection are engineered. The experiment received benchmark feedback.

## Paired replay

We rescanned all 341 photos with each seed's own support and calibration, starting from the incoming masks in memory. Both runs had a cutoff of 4.553. The five accepted peaks ranged from 7.27 to 12.86. Only damaged photos 061, 063, 069, 078 and 080 changed. All five previously had zero overlap. The warning on 063 was on the wrong part and the other four warnings were empty.

| Seed | Method | Structural Dice | Mean per damaged photo | Complete misses / 82 | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Incoming | 17.561% | 22.632% | 47 | 87.784% |
| 42 | Direct | 36.724% | 28.128% | 42 | 88.010% |
| 42 | Learned | 35.334% | 27.888% | 42 | 87.994% |
| 7 | Incoming | 18.387% | 21.292% | 46 | 89.136% |
| 7 | Direct | 37.543% | 26.787% | 41 | 89.342% |
| 7 | Learned | 35.963% | 26.473% | 41 | 89.324% |

Logical Dice remained 88.882% and 90.220% with 10 and 5 healthy alarms respectively. The two starts use the same photos. The larger search range accounts for the recovered examples. Direct thresholding gave better pooled and per-photo results in both runs. The learned outline often underestimated the width. There is no demonstrated advantage for the neural segmentation step in this comparison.

## Reproduction

```bash
python -m unittest tests.test_site_radial_scale tests.test_site_arc_search tests.test_site_arc_gap
python -m normal_parts.site_radial_scale_check "$BAGS"
python -m normal_parts.site_inventory_check "$BAGS" --partial --local --unseen --interior --bare-ends --arc-search --radial-scale direct
```

The comparison command fits the incoming detector once per seed and reports both outline controls. The last command selects the stronger control. Substitute `learned` for `direct` for the network. The optional radial check requires an enclosed bright band learned from the mobile inventory. It receives no product names or supplied part coordinates.

## Can a learned outline find tears missed by the inventory?

After checking oversized parts, 42 and 41 damaged bags still had no overlap. Several of the largest remaining defects were tears. We tested the existing [masked outline models](MASKED_OUTLINE.md) as a fallback on empty predictions. This preserves existing local warnings, including some on the wrong part.

The eligibility check measures how consistently normal products occupy the foreground. In the previous five-product comparison only bags passed. Each model estimates how the normal boundary should continue through a suspicious area. Two depth checks must agree on an exposed patch of background. One accounts for how much each location varies on healthy images. A nine-pixel dilation kernel expands the outline to cover rough edges.

We refit both models on healthy training and validation images and applied them to the direct scale replay. The area and intersection of every newly selected statistical outline matched the archived gap counts on those photos. These numbers come from applying the refitted models to the incoming masks in memory.

| Seed | Outline | Structural Dice | Mean per damaged photo | Complete misses / 82 | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | None | 36.724% | 28.128% | 42 | 88.010% |
| 42 | Neural | 49.802% | 42.103% | 27 | 88.165% |
| 42 | Statistical | 50.139% | 42.226% | 27 | 88.179% |
| 7 | None | 37.543% | 26.787% | 41 | 89.342% |
| 7 | Neural | 49.694% | 39.547% | 27 | 89.467% |
| 7 | Statistical | 50.918% | 40.885% | 26 | 89.494% |

The statistical model recovered 15 previously missed damaged photos per run. Both methods preserved logical Dice and healthy alarm counts. The neural fit improved on using no outline, but the simpler estimate still performed better. The three largest remaining complete misses in both statistical runs were 075, 068 and 067. Their annotations together cover 19,381 pixels.

```bash
python -m unittest tests.test_site_inventory_outline tests.test_masked_outline
python -m normal_parts.site_inventory_check "$BAGS" --partial --local --unseen --interior --bare-ends --arc-search --radial-scale direct --outline stat
```

Use `--outline learned` to repeat the neural comparison. The shared five-product check adds `--fragment` and passes all five roots to the same command.

## Fresh scale verification

The comparison command completed both seeds from disk. It reproduced the five accepted photos, calibration limit and all displayed pooled scores, per-photo means, misses and healthy alarm counts for the incoming search and both scale variants. This verification ends before the outline fallback. The [next experiment](SITE_INVENTORY_EDGES.md) examines previously unreported objects after the outline fallback.

## Fresh five-product evaluation through the statistical outline

Both runs refit the shared inventory model from the original photos. Each cell gives pooled Dice for seeds 42 and 7 respectively. This comparison predates the later edge, faint opening, link texture and partner checks.

| Product | Logical | Structural | Combined |
|---|---:|---:|---:|
| Juice bottle | 85.285 / 86.894% | 74.405 / 85.089% | 83.917 / 86.679% |
| Breakfast box | 86.994 / 83.958% | 75.441 / 68.964% | 84.087 / 80.240% |
| Screw bag | 88.882 / 90.220% | 50.139 / 50.918% | 88.179 / 89.494% |
| Pushpins | 91.390 / 91.620% | 54.536 / 55.300% | 90.744 / 90.986% |
| Splicing connectors | 94.022 / 93.994% | 14.767 / 15.699% | 89.918 / 89.898% |
| **All five** | **89.287 / 89.369%** | **67.344 / 65.358%** | **87.024 / 86.966%** |

The detector missed 24 and 21 of 561 logical cases, 173 and 166 of 432 damaged cases and raised 17 and 14 alarms on 575 healthy photos. Mean structural Dice per damaged photo was 37.796% and 39.339%. Only bottles passed the structural target, and only at seed 7.

```sh
python -m normal_parts.site_inventory_check pushpins splicing_connectors breakfast_box juice_bottle screw_bag \
  --partial --local --unseen --fragment --interior --bare-ends --arc-search --radial-scale direct --outline stat
```
