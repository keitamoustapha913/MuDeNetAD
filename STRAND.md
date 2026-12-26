# Following a thin component between two larger parts

A tiny scrape can cause two different errors. The detector can miss it entirely, or mark a whole connector because the connection looks wrong. On structural image 011 the first run highlighted 17,727 pixels for a 125-pixel defect. The second run highlighted nothing.

## Learning from good examples

The shared inspector first looks for two consistently separated parts. Only the connector collection qualified in the [five-product discovery check](ISLAND_SURPLUS.md). The direction between the parts determines whether to rotate the image. Their observed edges set the search window. The detector estimates the typical thickness of the colored material crossing the window and follows its center as it bends. It skips this training step unless at least 90% of normal training images yield usable traces.

Imagine straightening a curved wire before comparing different sections of its insulation. The existing StripNet practices finding synthetic changes to color, brightness and texture in those straightened samples. It sees the typical cross-section, deviations from that pattern and distance from the ends. Good training and validation examples set separate alarm thresholds near the ends and in the middle.

We tried three ways of using the result. Replacing every earlier prediction lost valid relationship warnings. Filling only empty predictions retained those warnings but left broad false alarms. The selected rule also replaces a warning covering between 5% and 50% of the photograph when the new area is less than one tenth as large. These are human-designed rules chosen after examining benchmark errors. The detector receives no product names or fixed part coordinates.

## Connector results

Each pair lists seeds 42 and 7. Structural misses count damaged photographs with zero overlap out of 85. The mean gives each damaged photograph equal weight.

| Strategy | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice | Misses |
|---|---:|---:|---:|---:|---:|
| Previous | 93.93 / 94.01 | 73.11 / 77.76 | 92.85 / 93.22 | 49.80 / 49.71 | 24 / 27 |
| Always replace when available | 91.45 / 91.67 | 76.05 / 76.69 | 90.75 / 90.94 | 53.07 / 54.01 | 18 / 18 |
| Fill empty predictions | 93.93 / 94.01 | 73.25 / 77.88 | 92.86 / 93.22 | 53.73 / 55.64 | 18 / 18 |
| Selected | 93.93 / 94.15 | 77.25 / 77.88 | 93.17 / 93.35 | 54.69 / 55.64 | 17 / 18 |

On image 011 the new masks cover 59 and 67 pixels, all inside the defect. Both still miss part of the damage. Narrowing large warnings accounts for much of the pooled improvement in seed 42. The smaller pooled change in seed 7 hides nine recovered cases. Neither run added false alarms on good connectors. Four and three remained respectively.

Training only the local network with seed 123 and replaying it against both baselines reduced misses to 16 and 17 but added two false alarms on good photographs in each comparison. This sensitivity check is not a third full training run. Structural image 045 shows another limitation. A loose fragment runs parallel to the main wire. Averaging the two paths points between them, producing no overlap with the fragment. Following separate objects could resolve this error.

## Reproduction

Use the connector dataset directory as ROOT and an existing output directory as OUT. Run the separate local model for seeds 42, 7 and 123. The two complete inspector runs write seed-only filenames in the same directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7 123; do
    python -m normal_parts.strand_check "$ROOT" "$seed" "$OUT"
done
for seed in 42 7; do
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT" --strand
done
python -m normal_parts.strand_results --live normal_parts_strand_live.json.xz
```

The last command checks the committed counts. Both archives group the individual JSON outputs by seed and then dataset directory name. The replay verifies the previous stages, reconstructs the selection decisions and compares the route, truth area, overlap and predicted area for each integrated prediction. Equal counts cannot establish identical mask shapes. The four collections without a qualifying pair reuse earlier verified results. This is a retrospective benchmark.

Fresh integrated fits at seeds 42 and 7 matched all 624 connector records. Separate local refits also repeated the same thresholds and per-image counts at both seeds.

## Follow-up experiment on loose material

A separate test keeps the main path and other disconnected regions apart. It looks for a component spanning at least 90% of the search window, then measures any additional region that touches neither end. Across good training and validation photographs the largest such region was 198 pixels. Using that limit alone confused background texture with loose material and reduced logical Dice to 91.06% and 91.28%.

The main path in good photographs contained 9.07 to 10.68 pixels of material per column on average. Requiring a loose region to fall in this range left two predictions. On structural image 045, 686 of 694 predicted pixels were inside the 764-pixel defect. On 053, 1,751 of 1,770 predicted pixels were inside the 1,883-pixel defect.

Replaying this one deterministic check against the two verified baselines raised structural Dice to 77.78% and 78.51%, with 17 misses in each run. Logical results and clean alarms were unchanged. This check is outside the integrated scores above. It relies on hand-designed connectivity rules and the two examples that motivated the investigation provide little evidence about new data.

```sh
python -m normal_parts.strand_check "$ROOT" 42 "$OUT" --loose
python -m normal_parts.loose_strand_results
```

Use a fresh output directory for this experiment. The replay reads the committed copy of the loose detector output in `normal_parts_loose_strand.json.xz`.
