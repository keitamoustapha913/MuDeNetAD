# Which shaft belongs to which head?

On screw bag 110 the detector found two heads but followed the same shaft twice. It measured 105 and 83 units in the first view. On healthy bags the usual endpoints are near 57 and 85. The resulting warning appeared on the far end of the longer screw. The missing material was at the opposite end of the shorter one.

## Correcting the direction

The optional `--redirect` review reuses the [mobile detector](SITE_SPAN_PARTNER.md), including the neural head and endpoint estimates and the shorter part's median silhouette. It does not need new labels. For a pair closer than the normal short span, sample 120 directions at each head. Average the image along each proposed shaft and compare its cross section with the learned silhouette. Ignore directions that pass within 1.5 learned scales of the other head over the first four scales. Remeasure the endpoints and reuse the original length assignment. On 110 this gave 39 and 83 in the first view in both runs.

We skip a possible third part. A nonempty prior must exactly equal the union of the four original length masks. This protects compact inventory and damage predictions, including a correct warning on damaged bag 054. At least three of four quarter turns must show nearby heads, at least three must change a direction by more than 30 degrees and at least three must report a length violation. Keep pixels supported by two or more views. If these conditions fail, preserve the original mask.

The angle grid, profile sampling, clearance and vote rules are engineered. The views are correlated. An exploratory convolutional direction classifier trained on 166 automatically identified healthy pairs still followed a neighboring screw on some failures. An unrestricted contrast comparison also moved a correct warning on parallel screws in bag 006. Benchmark inspection informed the decisions to restrict the search and use the learned cross section. This is a hybrid correction and needs independent evaluation.

## Paired replay

Each pair shows seeds 42 and 7. We recomputed four views on all 341 photos with the fitted span models and the [incoming masks](SITE_COLOR_REACH.md). The final implementation reconstructed the original length union from the view records and reproduced all 682 replay masks pixel for pixel when checked using cached centers and angles. This verification reuses fitted models. The other four products retain their prior counts.

| Measure | Previous | Allow directions through neighbor | Exclude neighbor |
|---|---:|---:|---:|
| Pooled logical Dice | 89.007 / 90.271% | 89.001 / 90.241% | 89.106 / 90.346% |
| Mean logical Dice per photo | 72.52 / 74.39% | 73.05 / 74.43% | 74.77 / 75.96% |
| Logical misses out of 137 | 5 / 4 | 4 / 4 | 1 / 1 |
| Healthy alarms out of 122 | 2 / 0 | 5 / 4 | 2 / 0 |
| Pooled structural Dice | 85.073 / 85.520% | 83.417 / 83.819% | 85.073 / 85.520% |

The selected check recovered 022, 037 and 110 in both runs and 094 in the first. On 096 it reduced false area but also removed some correct pixels. The remaining misses differ. In the first run the length measurements on 098 still looked normal in two views. In the second run the incoming mask on 094 came from a different check and was protected. All healthy and structural predictions stayed unchanged.

See the [photo counts](site_redirect_counts.csv) and [full command](SITE_INVENTORY_TOTALS.md#reproduction). Omit `--redirect` to reproduce the incoming method.
