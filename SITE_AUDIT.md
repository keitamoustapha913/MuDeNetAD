# Five-product audit after the aligned surface check

Both runs of the experimental pipeline passed all 15 pooled localization targets on the development benchmark. The largest remaining weakness is small physical defects in breakfast boxes. In one run we completely missed 44 of 90 damaged boxes despite a pooled structural Dice score above 86%.

## What passed

Each pair shows seeds 42 and 7. Logical and combined Dice must exceed 80%, structural Dice must exceed 85%. Each score pools pixel counts and includes false positives from normal photographs. Combined Dice uses all photographs once. These numbers come from the [aligned surface stage](SITE_WEAR.md).

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 86.11 / 86.17 | 85.91 / 85.82 | 86.08 / 86.13 |
| Breakfast box | 86.96 / 86.97 | 86.19 / 85.92 | 86.82 / 86.82 |
| Screw bag | 84.76 / 84.87 | 85.64 / 85.37 | 84.78 / 84.88 |
| Pushpins | 91.99 / 91.99 | 85.11 / 85.35 | 91.89 / 91.90 |
| Splicing connectors | 93.60 / 93.60 | 86.23 / 85.43 | 93.24 / 93.20 |
| All pixels pooled | 88.06 / 88.11 | 86.09 / 85.80 | 87.89 / 87.91 |

## What an individual inspection looks like

Each defective photograph has equal weight in the mean. A complete miss means zero intersection with the annotated pixels, even if a warning appeared elsewhere. Both runs raised alarms on 9 of 575 healthy products.

| Product | Mean logical Dice (%) | Mean structural Dice (%) | Logical misses | Structural misses |
|---|---:|---:|---:|---:|
| Juice bottle | 84.13 / 84.18 | 71.28 / 68.12 | 0 / 0 of 142 | 9 / 14 of 94 |
| Breakfast box | 81.22 / 82.03 | 34.87 / 38.76 | 2 / 1 of 83 | 44 / 40 of 90 |
| Screw bag | 74.05 / 75.89 | 75.30 / 75.30 | 5 / 4 of 137 | 6 / 6 of 82 |
| Pushpins | 87.51 / 87.53 | 78.75 / 79.45 | 0 / 0 of 91 | 1 / 1 of 81 |
| Splicing connectors | 80.07 / 80.66 | 58.54 / 57.69 | 4 / 4 of 108 | 16 / 15 of 85 |
| All defective photographs | 81.01 / 81.70 | 63.35 / 63.44 | 11 / 9 of 561 | 76 / 76 of 432 |

## How sensitive are these scores?

We removed one photograph at a time from the pooled counts, keeping all predictions fixed. All ten logical and combined targets stayed above threshold. Across all metrics, 13 of 15 targets in seed 42 and 12 of 15 in seed 7 survived every omission.

| Structural localization | Lowest Dice after one omission, 42 / 7 (%) | Omissions causing failure, 42 / 7 |
|---|---:|---:|
| Juice bottle | 85.19 / 85.09 | 0 / 0 |
| Breakfast box | 85.34 / 85.05 | 0 / 0 |
| Screw bag | 84.57 / 84.39 | 1 / 4 |
| Pushpins | 84.71 / 84.96 | 18 / 2 |
| Splicing connectors | 85.46 / 84.61 | 0 / 7 |

This measures sensitivity to the sample composition. It cannot establish generalization. The two runs share photographs and some decisions use both sets of predictions.

## Verification scope

Run the following command with paths to the five extracted category directories in any order.

```sh
python -m normal_parts.site_audit "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```

The audit matched all 1,568 photograph identifiers and ground-truth areas in both runs. It checks that the intersections are possible given the image sizes and recomputes pooled scores from per-photo counts. Earlier stages use archived predictions and sometimes infer the source of a warning from its area. The audit cannot reconstruct mask identity or independently verify every predicted pixel. The latest bag stages were separately refit and checked.

Training uses normal examples and simulated changes. The pipeline still uses hand-designed routing, measurements and decision rules. Reviewing benchmark failures informed development. A blind test and an end-to-end rerun from images remain necessary. The next priorities are learning why small physical defects blend into the material in breakfast boxes and improving per-photo logical performance on screw bags.
