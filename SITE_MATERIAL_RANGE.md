# Narrowing warnings for foreign objects

After the [center review](SITE_CENTER_REVIEW.md), three of the largest remaining errors per run were entire compartments highlighted for individual objects. We examined whether the learned material still dominated the region and whether one patch differed from its surroundings.

For a warning matching one full region, the neural classifier must still assign at least half the average interior probability to the expected material. We measure saturation on small windows and brightness variation on larger windows. For each measure we learn the lowest ratio of minimum to average on each region's interior across healthy training and validation photos.

If either ratio falls below its healthy minimum, take the stronger relative violation. Use the largest connected patch below the healthy 0.1st percentile. Require overlap with the interior and less than half the region's area. Expand a low-contrast patch by four grid cells to compensate for the smoothing window. The compactness check made no difference on these images.

For a region with a learned inventory, we also check whether an item extends into normally pale surroundings. Learn a saturation cutoff with Otsu's method on the 99th percentile training map. When the expected number of landmarks is present, count unusually saturated locations within 1.5 learned radii of each center. If this exceeds the healthy validation maximum, use the 95th percentile of those distances as an estimated radius. Only replace the warning if the estimated radius exceeds the usual one. This assumes a roughly circular component.

## Breakfast-box structural Dice

Pairs give seeds 42 and 7. Pooled scores include healthy alarms.

| Check | Pooled (%) | Mean per damaged photo (%) |
|---|---:|---:|
| Previous | 79.02 / 80.21 | 44.86 / 42.37 |
| Relative minimum | 81.25 / 82.38 | 45.79 / 43.43 |
| Expand smooth patch | 81.39 / 82.52 | 46.07 / 43.71 |
| Also check occupied background | 82.78 / 84.00 | 46.54 / 44.17 |

On physical box 024 the detector found 155 unusual locations against validation maxima of 48 and 80. The warning shrank from 81,984 to 27,145 pixels and retained 24,025 of 28,275 actual defect pixels. The other changes were 004 in both runs, 033 in the first and 011 in the second. Complete misses remained at 26 and 31 of 90. No healthy or logical predictions changed. Across five products structural Dice reached 69.47% and 68.70%.

We replayed both sets of 275 box masks from the previous experiment. The other products kept their previous counts. The shape, windows, thresholds and combination rules were designed after reviewing benchmark errors. A blind test is still needed. The full command follows.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --material-range
python -m unittest tests.test_site_material_range
```
