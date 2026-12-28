# Can one network find centers on different products?

When a camera moves, a component should move with the photograph. We tested whether a single neural network could keep track of the same centers on two products. In a screw bag the pieces move freely. On a pushpin tray the positions recur.

## Training without annotated centers

We ran the existing [route selector](SITE_ZOOM.md) on all five healthy collections. It selected four moving components on bags and fifteen stationary sites on trays. Bottles, boxes and connectors followed the spatial route and did not contribute training crops. The network receives grayscale images without product names.

The gradient detector gives a provisional position for each component. We scale the image using the discovered radius and generate 2,000 random crops per participating collection. Each crop is rotated by up to 20 degrees, scaled by a factor between 0.9 and 1.1 and translated. We apply the same transformation to the provisional positions. The network learns to predict a bright spot at each transformed center.

At inference, the shared model predicts a map for the whole image. For each existing candidate we take the center of mass of the squared responses within five map pixels. This lets several pixels contribute to a position. It still relies on the earlier detector to supply the population size, approximate scale and candidates. We also tested finding the strongest separated responses directly, without starting from candidate positions.

## Moving the camera

For each of 60 healthy validation bags and 69 healthy validation trays we generated two views with different random movements. We used the [pose experiment](SITE_POSE.md) ranges of up to four degrees rotation, four percent scale change and fourteen pixels translation per axis. The first movement set guided development. Both sets reuse the same products and the validation images also informed route selection.

We transform the centers found on the original image by the known camera movement, then match them one to one with detections in the edited image. Each cell gives the mean distance in pixels for movement seeds 16 and 73. Smaller is better. There are 240 matched centers per movement on bags and 1,035 on trays. This measures consistency. A consistently misplaced point can also have a small error.

| Method | Screw bags | Pushpins |
|---|---:|---:|
| Original gradient peaks | 1.320 / 1.310 | 2.886 / 3.151 |
| Same local averaging on the gradient map | 0.243 / 0.242 | 2.090 / 2.192 |
| Joint training, seed 42 | 0.161 / 0.165 | 1.610 / 1.650 |
| Joint training, seed 7 | 0.206 / 0.204 | 1.527 / 1.532 |
| Direct neural search, seed 42 | 0.164 / 0.780 | 1.609 / 1.569 |
| Direct neural search, seed 7 | 2.764 / 3.585 | 1.508 / 1.438 |
| Train on bags only, seed 42 | 0.138 / 0.141 | 3.872 / 3.957 |
| Train on trays only, seed 42 | 3.983 / 4.013 | 1.375 / 1.466 |

Local averaging explains much of the gain on bags. The learned map further reduced the mean on both products in both runs. With joint training and local refinement no shift exceeded the corresponding original search radius of 10 or 30 pixels. Direct neural search on bags sometimes matched the wrong part, with a worst error of 430.38 pixels. Training on only one product and applying that model to the other made both products worse than the original gradient peaks. Relearning from healthy examples of each new product remains important.

## Does steadier tracking improve logical localization?

We used the shared network to refine the positions supplied to the tray alignment model during fitting and inspection. We kept the original site template and occupancy model. This check covers the counting stage alone on 91 logical and 138 healthy tray photos, before later reviews. The second version of each photograph uses the same simulated movement protocol as the earlier pose experiment.

| View | Training seed | Original pooled Dice | Shared pooled Dice | Original healthy alarms | Shared healthy alarms |
|---|---:|---:|---:|---:|---:|
| Original | 42 | 92.42% | 92.66% | 0 | 1 |
| Moved | 42 | 92.68% | 92.80% | 0 | 2 |
| Original | 7 | 92.44% | 92.37% | 0 | 0 |
| Moved | 7 | 92.69% | 92.48% | 0 | 0 |

All eight evaluations missed 13 logical photos completely at this stage. Tracking improved consistently, but localization moved in opposite directions between training starts. The shared network remains experimental. The reported five-product pipeline still uses the previous pose estimator.

## Reproduction

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories. The two shorter runs use only the collections selected in the first run.

```bash
python -m normal_parts.site_beacon_check "${roots[@]}"
python -m normal_parts.site_beacon_check --separate "${roots[2]}" "${roots[3]}"
python -m normal_parts.site_beacon_pose "${roots[2]}" "${roots[3]}"
python -m unittest tests.test_site_beacon tests.test_peak_set
```

The center check prints the mean, 90th percentile, maximum and number of shifts above the original search radius. The pose check prints pooled Dice, mean Dice, complete misses, healthy alarms and the pooled pass flag.
