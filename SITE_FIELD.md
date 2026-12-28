# Learning how far a color change extends

The [previous standalone detector](SITE_REGION_MIXTURE.md) sometimes highlighted the same 49,157 pixels for a missing liquid, a low fill level and a small change to a label. In the first run the bottle masks had 2.09 million wrongly included or excluded pixels on logical defects and 1.15 million on structural defects. A relationship warning alone could not tell us how far a local change extended.

## Learning the region and its ends

The existing island detector groups healthy photographs by appearance and looks for a changing region surrounding a more stable patch. Its patch classifier predicts which appearance to expect. Of the five collections, only bottles supplied this layout. We use its longer image axis, measure the span of reliable color evidence and extend the cross section at each end. This lets the detector see changes beyond the normal fill boundary. No product names or supplied label coordinates enter the decision.

For each learned appearance, we estimate mean color and variation at each aligned location. Across each image strip we measure signed and absolute differences, with and without normalization by healthy variation. A small network learns to distinguish healthy measurements from simulated shifts in these features. A comparison uses a fixed threshold of two on the mean normalized absolute difference. Both methods smooth the evidence over nine strips and search in both directions at each end. We require runs longer than nine strips and longer than any comparable run in healthy validation. All four limits were nine for both methods and seeds.

We retain the previous prediction when too little healthy material remains or the rest of the profile also looks anomalous. This protects full-region warnings such as incompatible labels. The overlap check also preserves an existing warning if the new one is disjoint. The final check protects a warning that exactly matches the tracked component detector. A displaced label can change the color measurements at a boundary even when the liquid itself is fine.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --field
python -m unittest tests.test_site_field
```

The full command runs the previous comparisons and adds four options. We evaluated the extension by replaying the bottle predictions from the preceding five-product run. We checked every incoming bottle mask against the recorded pixel counts and kept the other four products unchanged. Each pair below gives seeds 42 and 7. Pooled scores include healthy false positives.

## Bottle results

| Option | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 142 | Physical misses of 94 |
|---|---:|---:|---:|---:|---:|
| Previous | 72.23 / 72.24 | 40.31 / 44.57 | 65.77 / 66.95 | 13 / 13 | 44 / 47 |
| Fixed threshold | 76.25 / 76.36 | 44.85 / 50.81 | 70.55 / 72.06 | 13 / 13 | 44 / 47 |
| Neural | 76.91 / 77.17 | 47.03 / 52.98 | 71.42 / 73.03 | 13 / 12 | 42 / 44 |
| With overlap check | 77.88 / 77.64 | 47.03 / 52.98 | 72.25 / 73.44 | 11 / 11 | 42 / 44 |
| Also protect tracked parts | 78.12 / 78.11 | 47.03 / 52.98 | 72.46 / 73.84 | 11 / 11 | 42 / 44 |

The final comparison recovered logical photos 085 and 116 and damaged photos 005 and 017 in both runs. The second also recovered damaged photo 008. Protecting tracked parts prevented a 73-point loss on displaced label 058 in both runs. Several structural outlines got worse, including 011 and 020 in both runs. The method tends to highlight an entire strip even if only part of its width changed. Mean structural Dice per damaged bottle rose from 21.71 / 22.11% to 27.09 / 28.07%.

## All five products

| Option | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 561 | Physical misses of 432 |
|---|---:|---:|---:|---:|---:|
| Previous | 81.25 / 81.55 | 41.99 / 41.96 | 75.87 / 75.98 | 47 / 43 | 248 / 248 |
| Fixed threshold | 82.02 / 82.34 | 43.03 / 43.04 | 76.86 / 77.00 | 47 / 43 | 248 / 248 |
| Neural | 82.15 / 82.49 | 43.49 / 43.46 | 77.03 / 77.17 | 47 / 42 | 246 / 245 |
| With overlap check | 82.30 / 82.56 | 43.49 / 43.46 | 77.17 / 77.24 | 45 / 41 | 246 / 245 |
| Also protect tracked parts | 82.33 / 82.63 | 43.49 / 43.46 | 77.20 / 77.30 | 45 / 41 | 246 / 245 |

Healthy alarms stayed at 34 and 35 of 575 in the final comparison. Bottles, boxes and bags still fall below 80% logical Dice individually. The aggregate physical scores remain far below target.

## Does the boundary follow the images?

With seed 42 we transposed every bottle training and validation image, refit region discovery and the boundary network and ran the transposed test photos. With empty incoming masks, the original model produced 64 neural proposals and the transposed model produced 63. After reversing the transpose, 63 pairs overlapped and pooled prediction agreement was 96.81% Dice. This measures consistency between the two runs. It is separate from accuracy against annotations.

The axis choice, simulated shifts, strip widths, thresholds and protection rules are design decisions informed by inspecting development errors. The experiment demonstrates a local improvement on this benchmark. Independent generalization and automatic discovery of the entire reasoning process remain open.
