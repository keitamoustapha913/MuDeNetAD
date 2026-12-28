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
