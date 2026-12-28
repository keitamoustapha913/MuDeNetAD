# Checking whether a length warning is real

Most remaining false alarms on healthy screw bags came from the initial length measurement. For example, on healthy bag 025 the detector measured 101 and 87 units along two predicted axes. A new search measured 56 and 87 in the first run, close to the usual 57 and 85. On healthy bag 008 in the second run, two proposals were opposite views of the same screw.

## How the check works

1. Only consider a warning that exactly matches the initial length mask and had no earlier alarm. This protects existing surface and inventory corrections.
2. Starting at the three highest scoring head locations, try directions every three degrees. Ignore the bright head when choosing the direction. One search uses the brightness profile across the common shaft. The other compares the whole shaft with both median appearances learned from healthy photos.
3. Reuse the neural endpoint estimator and the [length classifier](SITE_TWIN.md) on the newly aligned views. Ignore weak candidates and repeated detections of one part. A repeated candidate starts inside a stronger silhouette or overlaps it substantially.
4. Require the two strongest distinct measurements to match different healthy lengths within the validation tolerance. Reject a strong classifier contradiction. The classifier alone can confuse an unusually short screw with the normal short size.
5. If either search confirms the pair, clear the isolated warning unless a confirmed pair also has an independent third part. In that case run the [unexplained texture detector](SITE_DEBRIS.md) that the original warning bypassed. Keep the existing warning if it finds nothing.

The network weights, typical profiles, lengths and tolerances come from healthy photos. The two search methods, angle step, candidate count, duplicate checks, classifier veto and routing are engineered. In particular, a real part touching another part could be incorrectly merged with it.

## Results on 341 screw bags

Each pair shows seeds 42 and 7. Pooled Dice includes false positives on healthy photos.

| Method | Healthy bags flagged out of 122 | Structural Dice (%) | Logical Dice (%) |
|---|---:|---:|---:|
| [Previous](SITE_COMPLETION.md) | 11 / 12 | 80.03 / 78.27 | 94.70 / 94.62 |
| Common shaft profile | 7 / 4 | 80.74 / 80.44 | 94.72 / 94.67 |
| Whole shaft template | 5 / 3 | 81.21 / 81.21 | 94.73 / 94.69 |
| Combine searches | 4 / 2 | 81.32 / 81.33 | 94.73 / 94.69 |
| Reopen texture search | 4 / 2 | **81.32 / 81.86** | **94.73 / 94.69** |

All 137 logical defect masks stayed identical in each run. Their pooled Dice rose because fewer healthy pixels were marked. In seed 42 no damaged bag changed either. In seed 7 only damaged bag 065 changed. The previous warning covered 342 pixels and missed the defect entirely. The replacement covered 1,392 of the 1,699 annotated pixels with 1,942 predicted pixels, giving 76.46% Dice. Complete physical misses fell from seven to six in that run. Mean structural Dice per damaged photo was 72.10% and 72.71%.

A second fit of the length classifier and a new endpoint pass on eligible inputs reproduced all four masks on every bag under both seeds. The saved counts rule out an isolated length warning on the other four products.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --recheck
python -m unittest tests.test_site_recheck tests.test_extent_dense
```

Compare `completion_union`, `recheck_profile`, `recheck_template`, `recheck_distinct` and `recheck_extra`. The replay used cached upstream predictions and fitted models. The other products retain archived counts. Test failures guided the work. Independent blind evaluation is still needed.
