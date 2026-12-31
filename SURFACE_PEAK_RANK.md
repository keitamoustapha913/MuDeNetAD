# Can the strongest healthy marks teach the network what to ignore?

The [inventory surface study](INVENTORY_SURFACE.md) put its best candidate inside four missed defects. On a five-cell average those four peaks scored 13.35, 9.32, 14.70 and 18.73. A healthy validation peak reached 105.29. The highest healthy responses included gaps between pieces and natural recesses. Lowering a single threshold would admit many stronger healthy candidates.

## A controlled training comparison

We retained the strongest type-specific difference peak in each repeated item. A convolutional network receives a 33-pixel square around a candidate, local detail and the learned binary item type. Average scores over four rotations. To train, make dents or depressions on good crops, then extract the edited patch and the untouched patch at the same jittered location. No real defect annotation enters the fit.

The control treats only untouched patches as negatives. The second version assigns half the negative loss to the strongest natural peak in each sampled healthy crop. Both versions use the same initial weights, edits, rotations and training steps within a seed. Neither model receives coordinates.

For calibration, use the largest unedited candidate score across 62 healthy validation boxes. We separately edit all 186 validation crops with random seed 815 and score the known simulated locations. This is a sensitivity test at a supplied point using the same generators as training. It skips the search problem and reuses the validation images.

| Training | Seed | Edited beats clean /186 | Edited above limit /186 | Healthy alerts /102 | Correct real peaks above limit /90 |
|---|---:|---:|---:|---:|---:|
| Control | 42 | 185 | 79 | 0 | 0 |
| Strong healthy peaks | 42 | 186 | 154 | 1 | 1 |
| Control | 7 | 186 | 95 | 2 | 0 |
| Strong healthy peaks | 7 | 186 | 151 | 2 | 1 |

The two stronger fits localized different already-detected defects, 054 and 071. Neither located any of the seven baseline misses above threshold. The large improvement on artificial dents overstated the benefit on real photographs. A single model remains unsuitable for adding new alarms. These are point measurements on the development benchmark. The live detector is unchanged.

Run `python -B -m surface_peak_check BREAKFAST_ROOT` to reproduce the [two runs](surface_peak_results.txt). Correct real peaks above limit are the intersection of the top-hit and structural-alert indices. Those indices follow sorted structural filenames.
