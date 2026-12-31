# Learning local compatibility over the full image

The [reach study](LANDMARK_REACH.md) found that defects often fall outside the selected landmarks. We give every cell about 12 pixels wide a chance to raise an alert. The network learns an embedding per grid position and compares it with the cell's mean color, color variation and brightness detail. A second version also sees the eight cells two and six steps away along the axes.

We contrast a genuine cell with a random substitution. Half of the substitutions keep the grid position and sample a training photograph independently. The rest draw a cell from anywhere. This lets the model learn expected appearance at each location and whether surrounding cells agree. Some substitutions are still plausible. A swap can even select the original cell. The position control receives the identical minibatches with surrounding inputs zeroed. Same-position substitutions are indistinguishable to this control.

Each category uses the same fitting algorithm with its own normal images. The models see no defect labels, component coordinates or product identifiers. We center scores by the median at each validation position, divide by the median absolute deviation with a pooled floor, smooth over neighboring cells and use the largest healthy validation response as the cutoff. We resize scores onto the annotation grid before applying the cutoff.

## Results across 1,568 photographs

All entries are standalone pooled Dice percentages, with seed 42 followed by seed 7. Healthy alarms contribute to both split scores.

| Product | Logical position | Logical with context | Structural position | Structural with context |
|---|---:|---:|---:|---:|
| Juice bottle | 7.18 / 8.90 | 6.64 / 4.95 | 0.46 / 0.58 | 8.94 / 4.53 |
| Breakfast box | 31.17 / 29.67 | 0.45 / 0.71 | 0.25 / 0.29 | 0.65 / 0.89 |
| Screw bag | 0.01 / 0.00 | 0.00 / 0.00 | 12.96 / 7.82 | 1.88 / 0.98 |
| Pushpins | 0.44 / 0.62 | 0.12 / 0.00 | 15.10 / 16.41 | 13.54 / 13.81 |
| Splicing connectors | 2.56 / 2.90 | 0.04 / 0.10 | 0.00 / 0.08 | 10.02 / 10.90 |

The position model exceeded the 28.20% logical ceiling for breakfast box landmark windows at both seeds. It touched 31 of 83 logical defects and raised no healthy box alarms. Context helped locate physical damage in connectors, with overlap on 16 and 20 images instead of zero and one. It reduced logical Dice on every product or left it near zero. Healthy pushpin alarms increased from 4 and 0 to 10 and 11. The findings argue against assuming a larger input improves every inspection. Neither model is suitable for replacing the main inspector.

The [records](dense_compatibility_results.txt) contain all thresholds and split scores. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m dense_compatibility_check "$@"` with the five product directories and `python -B -m unittest tests.test_dense_compatibility`. The tests cover a hidden center, padding at image edges, a correlated synthetic grid and constant images.

## Extending an outline without triggering another alarm

An unusually strong pixel can be evidence for a defect even if much of the surrounding damage produces weaker scores. We reran all 20 model configurations, retaining only connected regions that include at least one pixel above the original alarm limit. Eight-connected neighbors can join down to half the limit or the 99.5th percentile of the smoothed healthy validation scores. The strict comparison reproduced every split summary from the first study. The number of empty predictions and healthy alarms stayed fixed in every comparison.

| Product | Position combined Dice, strict → percentile | Context combined Dice, strict → percentile |
|---|---:|---:|
| Juice bottle | 6.33 → 17.45 / 7.85 → 21.76 | 6.95 → 27.99 / 4.90 → 23.38 |
| Breakfast box | 24.64 → 48.14 / 23.42 → 48.87 | 0.49 → 2.44 / 0.75 → 2.94 |
| Screw bag | 0.31 → 0.58 / 0.17 → 0.38 | 0.04 → 0.24 / 0.02 → 0.22 |
| Pushpins | 0.71 → 1.64 / 0.91 → 1.70 | 0.44 → 0.90 / 0.31 → 0.48 |
| Splicing connectors | 2.43 → 11.86 / 2.75 → 14.20 | 0.67 → 1.60 / 0.81 → 1.86 |

Combined Dice increased in every comparison. Physical damage on pushpins was a counterexample at the split level. At seed 42 the position model fell from 15.10% to 7.49% structural Dice. Broadening masks incurs more false positives on photographs that already have an alarm.

On breakfast logical defects the position model rose from 31.17% / 29.67% to 58.21% / 59.00%. Recall rose from 18.47% / 17.42% to 43.18% / 44.10% and precision fell from 99.68% / 99.97% to 89.31% / 89.12%. The same 52 of 83 logical photos still had empty masks at each seed, accounting for 49.18% / 48.57% of defect pixels. Even perfect outlines on the alerted images would fall short of 80% pooled Dice. The next comparison needs to change how the detector raises alarms.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m dense_growth "$@"` to reproduce the [full comparisons](dense_growth_results.txt), and `python -B -m unittest tests.test_dense_growth` to verify connectivity and thresholds.
