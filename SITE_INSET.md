# Is the moving part itself damaged?

After the [boundary experiment](SITE_FIELD.md), all 11 completely missed logical bottle photos involved a moved or absent fruit icon. Some physical defects on the same label caused a 49,157-pixel relationship warning for a defect of only a few hundred pixels. The surrounding liquid could be normal even when the icon classifier predicted another variant.

## Comparing the inside of a part with its surroundings

The detector takes the moving part closest to the previously discovered inner region. It repeatedly aligns good examples and averages them by appearance group. We downweight areas that differ across groups when aligning the next round. This lets the common label frame guide alignment even when its contents change.

We allow a small additional offset inside the aligned patch and remove the median color difference per channel. If any healthy template fits well, we keep the earlier relationship decision. Otherwise we compare the patch with the template expected from its surroundings. This distinction matters for a correctly printed label on the wrong bottle.

A small neural network learns to identify local changes from four scales of differences. We train on healthy residual maps with simulated increases inside random circles. The simple comparison uses a fixed threshold on smoothed differences. We tested two ways of deciding when to use a local outline.

- The area check compares the number of flagged pixels against the largest count on healthy validation images. It produced one extra healthy alarm in each run.
- The peak check requires a strong local discrepancy against every template. Its limit is the largest smoothed discrepancy against the expected template in healthy training or the nearest matching template in validation. Both runs learned a limit of 43.88. This eliminated the extra alarm.

For earlier whole-region warnings we also tested removing the two tracked label footprints from the surrounding material and including the variable part of the inner label when its identity conflicts. The final option combines the new neural outline with an earlier warning if the two are disjoint or the new damage covers more than one third but less than the entire tracked patch. On physical photo 078 the earlier warning and the new patch found separate parts of the damage.

## Bottle results

Each pair gives seeds 42 and 7. A complete miss has zero overlap. Pooled scores include false positives on healthy photos.

| Comparison | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 142 | Physical misses of 94 |
|---|---:|---:|---:|---:|---:|
| Previous | 78.12 / 78.11 | 47.03 / 52.98 | 72.46 / 73.84 | 11 / 11 | 42 / 44 |
| Fixed threshold with area check | 79.22 / 79.22 | 69.21 / 69.23 | 77.92 / 77.84 | 3 / 3 | 19 / 18 |
| Neural with area check | 80.12 / 80.11 | 66.61 / 66.73 | 78.27 / 78.19 | 0 / 0 | 23 / 21 |
| Also remove tracked footprints | 83.32 / 83.46 | 69.84 / 69.95 | 81.48 / 81.52 | 0 / 0 | 24 / 22 |
| Fixed threshold with footprints and peak check | 83.34 / 83.49 | 71.78 / 71.80 | 81.83 / 81.86 | 0 / 0 | 19 / 18 |
| Neural with footprints and peak check | 83.32 / 83.46 | 72.26 / 72.33 | 81.87 / 81.90 | 0 / 0 | 19 / 18 |
| Also combine independent evidence | 83.32 / 83.46 | 72.66 / 72.95 | 81.90 / 81.96 | 0 / 0 | 19 / 18 |

Both final runs recovered all 11 missed logical photos and recovered 23 and 26 damaged bottles. No previously overlapping prediction became a complete miss. Mean Dice per logical bottle rose to 84.58% and 84.73%. Mean Dice per damaged bottle was only 54.09% and 54.72%. Both runs still missed all six missing-print cases 058–063 on the other label. Most of the gain comes from alignment and deciding which region to outline. The neural classifier gave a small structural advantage over the fixed threshold and slightly lower logical Dice with the same peak check.

## Across five products

| Comparison | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 561 | Physical misses of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 82.33 / 82.63 | 43.49 / 43.46 | 77.20 / 77.30 | 45 / 41 | 246 / 245 | 34 / 35 |
| Final | 83.18 / 83.51 | 47.15 / 46.04 | 78.75 / 78.61 | 34 / 30 | 223 / 219 | 34 / 35 |

The new check requires both a discovered appearance region and tracked parts. Only the bottles supplied these in the five-product run. We refit the new stage for both seeds, checked every incoming bottle mask against the earlier counts, scored all 330 bottle photos per seed and retained the other four products' previous results. The full command below includes all earlier controls.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --inset
python -m unittest tests.test_site_inset
```

The geometry comes from normal examples. Alignment windows, thresholds, simulated changes and combination rules remain engineered. Reviewing test failures influenced these choices. The results are retrospective and separate from the earlier hybrid detector.
