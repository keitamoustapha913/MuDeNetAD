# Finding a bent or shortened end on a rotating component

The [additional material study](SHARED_ADDITIONS.md) left every damaged pixel unmarked in the last 16 pushpin damage photos. A component can still have the expected color, size and location when its thin metal end is bent. A camera location alone gives little evidence because each component can turn.

## Discover which end to inspect

We reuse the [learned body shape](SHARED_FRAGMENTS.md) and its estimate of how far the body extends from the center. We compare colored components between 75% and 125% of typical size against rotations of that shape at three-degree intervals. We sample outward from both ends of the best match. The direction is chosen once per collection from healthy examples, so even a missing extension has an expected location.

Only matches above 0.9 enter training. We require at least as many examples as training photos. The median line strength at the stronger end must reach 0.6 and exceed the other end by at least 0.2. The check declines ambiguous collections. The detector receives no compartment coordinates, component length or fixed direction.

## Learn synthetic breaks and bends

We reuse the [earlier extension networks](SHARED_SITE_TIP.md) with the newly aligned examples. One classifier distinguishes healthy, shortened and bent crops. A second network predicts the affected pixels, including both the missing part of the original straight line and its displaced continuation. We simulate damage on healthy examples, keeping a portion unchanged.

At inspection we reject weak body matches and check the opposite end for evidence of reversed alignment. A classifier can mistake an intact extension shifted a few pixels for a bend. We therefore search seven starting offsets and five slopes for a continuous line. We reject line strength above 0.9 and add 20 times the difference between 0.87 and line strength to the classifier margin. We compare the strongest score with the maximum on healthy validation images, with a floor of zero.

A prior warning above 20 pixels stays unchanged. Smaller warnings are retained and can be extended with a candidate covering at least 24 pixels before union. The network control omits the line adjustment and its rejection threshold. The geometry control uses the adjusted ranking but draws the missing or displaced part using the earlier connected-line procedure.

The line features, alignment procedure, simulated edits and thresholds are engineered. The method assumes a visible narrow extension with suitable brightness and color contrast. We inspected benchmark failures during development. These results remain retrospective.

## Pushpin results

Pairs show seeds 42 and 7. Each comparison starts with the same earlier predictions.

| Method | Logical Dice | Structural Dice | Combined Dice | Damage hits out of 81 | Mean damage Dice per photo | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|---:|---:|
| Previous inspector | 86.731 / 86.826% | 70.834 / 73.895% | 86.524 / 86.656% | 46 / 47 | 44.633 / 47.274% | 5 / 6 |
| Neural ranking and outline | 86.711 / 86.799% | 73.055 / 76.019% | 86.535 / 86.671% | 65 / 65 | 60.320 / 62.840% | 9 / 11 |
| Line adjustment and geometric outline | 86.731 / 86.826% | 75.372 / 78.151% | 86.571 / 86.703% | 65 / 66 | 61.962 / 64.584% | 5 / 6 |
| Line adjustment and neural outline | 86.731 / 86.826% | 74.941 / 77.760% | 86.566 / 86.699% | 65 / 66 | 60.908 / 63.465% | 5 / 6 |

The geometric outline scored 0.431 / 0.391 percentage points higher than the neural outline. We retain the neural outline in this experiment to measure how much localization can be learned. The line check remains important. Without it, healthy alarms increased by four / five.

Both runs recovered 19 additional damage photos, including 12 of the final 16. Logical Dice, all 91 logical hits and the number of healthy alarms stayed unchanged. Structural Dice remains below 85%. Among the remaining misses are components with a damaged colored end that still have their thin extension.

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins the report refits the earlier silhouette and addition checks and verifies the previous pooled scores and counts before evaluating the new masks. The other four products reuse archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_ends_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_ends_42.txt) · [Seed 7 report](shared_ends_7.txt)
