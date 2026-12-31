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
