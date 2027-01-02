# How far does an unfamiliar part extend?

The [experimental mobile inspector](SHARED_DENSE_SILHOUETTE.md) could miss an unusually large part or highlight only a small patch of it. Bag 075 alone had 9,439 missed pixels in both runs. The opening was visible, but a second edge near its center made it hard to tell where the part ended.

## Learning from intact parts

The [rim study](normal_parts/shared_dense_rim.py) reuses the [opening finder and small neural network](normal_parts/shared_aperture.py). The earlier approach needed an existing part outline to teach the network. Here the training examples come directly from repeated changes in brightness.

1. Find the largest roughly circular dark opening inside the region normally covered by the product. Search in 96 healthy training photos and 60 healthy validation photos. The largest observed radius was 16.794 pixels. Allow one extra pixel for measurement variation.
2. On the training photos, follow 256 lines out from each center. Find the distance where brightness tends to drop across many directions. Allow each line to shift to a nearby edge. These estimated boundaries provide provisional labels for teaching the network.
3. Learn which local brightness patterns resemble a boundary. On a new photo with an unusually large opening, compare three ways of drawing around the part. Use the brightness drop alone, the network alone, or their product. Keep the opening itself clear.
4. Replace the previous warning on qualifying photos. This can remove an unrelated warning and could hide a second defect. Leave every other mask unchanged.

The code uses no product name to choose a location. The round opening, search range, brightness direction and replacement rule remain hand-designed. Only screw bags qualified for the earlier inventory route. The main five-product inspector is unchanged.

## Comparison on 341 test bags

Pairs show [seed 42](shared_dense_rim_42.txt) and [seed 7](shared_dense_rim_7.txt). A hit requires at least one correct pixel. The mean gives each damaged photo equal weight.

| Method | Physical hits out of 82 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 48 / 44 | 38.868 / 35.839% | 47.636 / 41.901% |
| Brightness drop | 53 / 50 | 44.138 / 41.580% | 58.703 / 53.399% |
| Network | 53 / 50 | 45.134 / 41.847% | 62.855 / 53.999% |
| Joint | 53 / 50 | 45.092 / 42.531% | 62.834 / 57.360% |

The size check found the same seven candidates in each run. The network improved how closely the outline followed the part. On bag 075 the brightness drop alone gave 22.5% Dice. The network alone gave 96.1 / 36.0%, while combining the two gave 95.6 / 95.8%. That single large object accounts for much of the advantage over the brightness check. The joint method was more consistent across runs, although the network alone scored slightly higher in the first run.

The joint check kept logical hits at 130 / 117 of 137 and healthy alarms at 1 / 2 of 122. Combined pooled Dice reached 92.596 / 92.121%. This still leaves 29 / 32 complete physical misses. Development used benchmark feedback, so an independent test is needed.

## Reproduce

The [report](normal_parts/shared_dense_rim_report.py) starts from the committed endpoint masks, refits the torn packaging check and trains the boundary network. It reads defect annotations only for scoring.

```bash
for seed in 42 7; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_dense_rim_report "$seed" \
    "shared_dense_extent_$seed.txt.xz" .artifacts/cross/screw_bag
done
```

To save all 341 joint predictions, append a fresh archive path such as `"/tmp/rim_$seed.txt.xz"` after the product directory. The [seed 42 archive](shared_dense_rim_42.txt.xz) and [seed 7 archive](shared_dense_rim_7.txt.xz) use the same packed format as the [endpoint archives](SHARED_DENSE_EXTENT.md).
