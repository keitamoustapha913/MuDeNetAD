# What happens when a normal part moves a little?

A perfectly healthy label can cover a different patch of glass in each photo. The [earlier study](SHARED_DENSE_SCALE.md) compared a patch with the average appearance at its position. This experiment compares it with actual examples and tests whether looking a few pixels away helps.

**Looking nearby helped across all five products for color.** It raised the number of damaged photos with any correct overlap from 20 to 64, while healthy alarms fell from seven to four. Bottles account for 34 of the 44 additional hits by count. The neural features gained six and two hits across the five products. Neither approach comes close to the main inspector, which remains unchanged.

## Moving only the search window

Each row uses the same photos and patch grid for both searches. The fixed search uses the closest of 96 healthy examples at that position. The nearby search also allows one grid step in each direction. Both set their own thresholds on the same healthy validation photos.

| Product | Color hits fixed → nearby | Healthy alarms fixed → nearby | Nearby pooled structural Dice |
|---|---:|---:|---:|
| Juice bottle | 14 → 48 of 94 | 0 → 0 | 54.92% |
| Breakfast box | 3 → 4 of 90 | 0 → 0 | 0.94% |
| Screw bag | 0 → 2 of 82 | 2 → 1 | 2.32% |
| Pushpins | 0 → 3 of 81 | 0 → 2 | 10.71% |
| Splicing connectors | 3 → 7 of 85 | 5 → 1 | 12.17% |

A higher hit count can hide worse outlines. On breakfast boxes the color score fell from 1.04% to 0.94%. The pushpin gain came with two new false alarms. Moving the search window also increases the number of examples available for comparison. These results cannot isolate actual component motion from the effect of a larger reference set.

## What did the network retain?

The [patch comparisons](shared_dense_neighbors.txt) use either measured color or 16 early network signals. We also [trained a linear layer](normal_parts/shared_dense_readout.py) to predict color from those signals using only healthy training patches. The [predictions](shared_dense_readout.txt) had root mean square errors of 10.76 to 29.83 levels on a 0–255 scale across the ten validation runs. This measures how easily a linear layer can recover local color. A nonlinear decoder might recover more.

Each pair gives seeds 42 and 7. Color uses no network weights, so it repeats exactly. A peak counts when the strongest point lands on the defect before thresholding. A hit requires at least one correct pixel after thresholding. Mean Dice gives each of the 432 damaged photos equal weight, including misses. Alarms count the 575 healthy photos with any prediction. Logical defects are excluded.

| Signals and search | Peaks | Hits | Healthy alarms | Mean Dice |
|---|---:|---:|---:|---:|
| Color fixed | 128 | 20 | 7 | 2.61% |
| Color nearby | 170 | 64 | 4 | 8.93% |
| Color scaled | 155 | 52 | 10 | 7.03% |
| Neural fixed | 82 / 91 | 22 / 17 | 7 / 10 | 2.17 / 2.02% |
| Neural nearby | 97 / 95 | 28 / 19 | 9 / 7 | 3.08 / 2.17% |
| Neural scaled | 71 / 95 | 19 / 16 | 13 / 11 | 1.67 / 1.65% |
| Predicted color fixed | 85 / 75 | 9 / 14 | 12 / 8 | 0.98 / 1.57% |
| Predicted color nearby | 85 / 68 | 19 / 20 | 3 / 4 | 1.66 / 2.05% |
| Predicted color scaled | 74 / 70 | 23 / 20 | 10 / 9 | 1.92 / 1.88% |

Predicting color from the network did not recover the advantage of measuring it directly. The next design should preserve color alongside learned features and test their contributions separately. A major weakness remains on movable parts. Neither neural search found a damaged screw bag or pushpin in either run.

## Reproduction

We reused the [adapted models](SHARED_DENSE_TRANSFER.md) with one product held out during initial training, then adapted on simulated damage in healthy target patches. The commands below retrain them. All products use the same search settings.

1. Resize proportionally to a long edge of 320. Average a 3 × 3 neighborhood on the half-resolution feature grid and sample every second position. Each grid step now represents four pixels in the resized photo.
2. Compute the minimum Euclidean distance to healthy patch examples. For the scaled version, divide nearby distances by the typical distance at that site. Estimate it from the 96 training images by excluding each image from its own search at every offset. Use the root mean square with 10% of the global mean square and 0.000001 added before taking the square root.
3. Smooth distances over a 3 × 3 grid neighborhood. Keep connected regions above half the maximum healthy validation score if they contain a point above that maximum. Resize masks to the evaluation grid using nearest neighbors.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.shared_dense_neighbors "${roots[@]}" > neighbors.txt
python -m normal_parts.shared_dense_readout "${roots[@]}" > readout.txt
diff -u shared_dense_neighbors.txt neighbors.txt
diff -u shared_dense_readout.txt readout.txt
```

All results are retrospective. Reusing the development benchmark cannot establish generalization to unfamiliar products.
