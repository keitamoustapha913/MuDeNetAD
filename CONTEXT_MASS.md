# How much evidence should trigger a surface warning?

The [paired inventory review](MOVING_SUPPORT.md) left 70 or 71 of 82 damaged screw bags without correct overlap. Its two roles can expose substitutions, but damage away from a recognized part needs a separate signal. We tested the [neural surface detector](CONTEXT_DENSITY.md) on previously empty predictions and checked its calibration across all five collections. The [full hybrid evaluation](SURFACE_JOINT.md) remains unchanged.

## Connected regions

A single bright response can trigger a large mask. We compared the highest score with the sum of scores above a healthy threshold in each connected region. The threshold is the 99.5th percentile of validation pixels. Each statistic must exceed its largest value across the healthy validation images. The runner also tests dividing the sum by the square root of the region area, plus intersection and union with the peak decision.

These are standalone surface predictions on 1,568 development photos. Pairs give seeds 42 and 7. Structural Dice is pooled in percent. The expanded threshold uses the highest score on both training and validation photos. Training images have already influenced model fitting, so they provide additional examples of normal variation with no independent validation guarantee.

| Product | Peak | Sum | Expanded peak | Healthy alarms, peak | Healthy alarms, sum | Healthy alarms, expanded |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottles | 43.70 / 48.29 | 51.14 / 51.96 | 42.58 / 47.25 | 4 / 2 | 2 / 2 | 1 / 1 |
| Breakfast boxes | 0.04 / 0.03 | 0.76 / 0.00 | 0.04 / 0.03 | 0 / 0 | 0 / 0 | 0 / 0 |
| Screw bags | 39.84 / 36.96 | 39.50 / 34.69 | 28.13 / 33.94 | 2 / 3 | 2 / 2 | 0 / 0 |
| Pushpins | 3.87 / 4.48 | 2.99 / 2.99 | 4.73 / 5.47 | 28 / 25 | 37 / 43 | 16 / 10 |
| Splicing connectors | 27.27 / 16.67 | 38.66 / 32.77 | 16.28 / 12.24 | 4 / 4 | 6 / 5 | 2 / 2 |

The sum raised pooled structural Dice from 15.93 / 16.13 to 18.78 / 17.65 and increased healthy alarms from 38 / 34 to 47 / 52. Expanded peaks reduced alarms to 19 / 13 but lost connector coverage. We also compared a position-dependent ceiling derived from training maxima in neighborhoods of 1, 9 and 33 across, with the largest validation excess as a buffer. For bags the 9-wide option raised coverage after inventory review but retained false alarms. No single setting worked reliably across products.

## Preserving prior warnings on screw bags

First keep all nonempty inventory warnings. For remaining photos, the position network normalizes features separately at each location. When it stays silent, the second network uses collection-wide normalization and the expanded peak threshold. Both networks train with synthetic changes to normal measurements. The table covers 341 test photos including 122 healthy bags.

| Review | Structural Dice | Mean per damaged photo | Overlap of 82 | Healthy alarms |
|---|---:|---:|---:|---:|
| Inventory only | 5.13 / 5.55 | 8.12 / 8.48 | 12 / 11 | 0 / 0 |
| Collection peak | 41.50 / 38.90 | 24.43 / 22.19 | 34 / 30 | 2 / 3 |
| Expanded peak | 30.20 / 36.08 | 16.44 / 17.76 | 25 / 24 | 0 / 0 |
| Position only | 29.34 / 23.14 | 17.41 / 18.39 | 23 / 24 | 0 / 0 |
| Expanded then position | 29.95 / 37.37 | 16.44 / 19.15 | 25 / 26 | 0 / 0 |
| Position then expanded | 29.58 / 38.34 | 18.26 / 20.52 | 25 / 26 | 0 / 0 |

Position first improved mean structural Dice over either single conservative check in both fits. Its pooled score at seed 42 fell below the expanded peak alone. Logical Dice stayed at 84.327 / 84.347 and combined Dice reached 83.486 / 83.581. The remaining 57 / 56 physical misses are substantial. The choice followed retrospective comparisons on familiar photos. These data do not establish deployment performance.

## Reproduction

Use the vision environment. The comparison checks the original per-photo peak counts against the earlier archive. The position comparison reuses recorded counts with the same annotation sizes. The live check independently refits both surface networks, reads every previously empty bag photograph and measures the resulting mask. Both approaches gave identical rounded aggregate results. Prior inventory masks enter via archived counts because the procedure never edits existing warnings.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m context_mass_check "${roots[@]}"
python -B -m context_cascade_check .artifacts/cross/screw_bag
python -B -m unittest tests.test_context_mass tests.test_context_density tests.test_moving_pair tests.test_moving_support
```

For inference, pass stacked training and validation observations from context_density.observe to SurfaceCascade(train, valid, seed). Call refine(image, prior) with the original BGR photograph and the existing boolean mask.
