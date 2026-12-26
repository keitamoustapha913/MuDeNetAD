# When should color replace a larger warning?

On one connector with a discolored wire, the first detector marked 17,128 pixels and hit 178 of the 2,758 defective pixels. A color comparison marked 2,177 and hit 2,145. But an unusual patch on a bottle can also be one small part of a much larger mismatch between the label and the liquid. Replacing the warning on every strong peak dropped combined bottle Dice below 80% in both runs.

The [new selector](normal_parts/color_majority.py) keeps the [previous fallback](COLOR_DISTANCE.md) when there is no warning. To replace a warning it requires a peak above twice the normal validation maximum and more than half of the proposed color pixels above the full fine-scale distance threshold. The proposal itself uses the existing quarter threshold. The rule uses the same inputs on every product and can select a smaller or larger region. It does not use a defect label, product name or coordinates. The thresholds are human choices informed by benchmark errors.

## Results from saved predictions

Structural Dice percentages are shown in seed order 42 / 7. The middle column removes the majority condition.

| Product | Previous fallback | Strong peak alone | Strong peak and majority |
|---|---:|---:|---:|
| Juice bottle | 62.26 / 65.40 | 33.91 / 37.69 | 62.26 / 65.40 |
| Breakfast box | 84.51 / 80.05 | 84.68 / 80.23 | 84.56 / 80.06 |
| Screw bag | 37.27 / 45.89 | 35.63 / 45.98 | 37.36 / 46.11 |
| Pushpins | 67.88 / 66.83 | 69.11 / 66.47 | 69.11 / 66.47 |
| Splicing connectors | 29.94 / 39.51 | 31.56 / 41.57 | 31.42 / 41.34 |
| Pooled | 69.81 / 70.57 | 65.35 / 66.47 | 70.18 / 70.85 |

Mean Dice per damaged image rose from 38.08 / 38.14 to 38.96 / 38.73. Complete misses fell from 176 to 175 in seed 42 and stayed at 176 in seed 7. Pushpin pooled Dice fell in seed 7 even though its mean per damaged image improved. Logical Dice and false alarm counts stayed unchanged with the majority condition. Combined Dice across five products reached 89.45 / 89.39. The shared approach still passes 10 of 15 targets.

The comparison replays per-image counts from the two color archives. It chooses between whole masks using only threshold flags and predicted area. Correctly localized pixels are used only for evaluation. Each run covers the same 1,568 photographs. This is a retrospective comparison.

```bash
python -m unittest tests.test_color_majority tests.test_color_mass_gate tests.test_color_distance
python -m normal_parts.color_majority_results
```

For a fresh fit use `MajorityInspector.learn(train, val, seed).predict(image)` or pass `--majority` to `normal_parts.repeated_inspector_check` with the seed, dataset root and output directory.
