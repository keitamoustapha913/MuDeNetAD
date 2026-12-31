# Combining multiple views of a region

Choosing a [single partition](PROFILE_SELECTION.md) can merge distinct materials or treat their boundary as a separate group. We let all seven partitions from two through eight groups vote on each cell. Each partition casts one vote using its whole region and one using the interior only. Eight of fourteen votes mark a cell. The stricter comparison uses only interior votes and requires six of seven. We explored the vote thresholds on breakfast boxes during development.

The same two trained networks also supply [local region alarms](DENSE_REGIONS.md) at the 99th percentile. We take their union on the grid. For the local-first comparison, any local alarm supplies the entire photo's mask. The majority mask applies only when the local detector stays quiet. Reversing this order tests outline choice while holding alerted photographs fixed. The same conditions run on each collection. Pair A uses 42 and 7. Pair B uses 13 and 31.

## Logical localization

All values below are pooled Dice percentages, with A then B. The last column gives the number of good photos flagged when local predictions take priority.

| Product | Local only | Majority only | Majority first | Local first | Healthy alarms |
|---|---:|---:|---:|---:|---:|
| Breakfast box | 65.30 / 65.19 | 68.92 / 58.14 | 68.92 / 58.14 | 78.77 / 71.86 | 0 / 1 |
| Screw bag | 0.24 / 0.16 | 0.11 / 0.00 | 0.21 / 0.04 | 0.30 / 0.15 | 7 / 9 |
| Pushpins | 0.34 / 1.24 | 42.84 / 40.68 | 42.39 / 40.34 | 37.87 / 36.85 | 16 / 22 |
| Splicing connectors | 18.59 / 20.18 | 51.19 / 50.63 | 51.68 / 51.23 | 18.09 / 19.96 | 5 / 5 |
| Juice bottle | 25.55 / 26.68 | 36.17 / 37.19 | 36.28 / 37.16 | 40.06 / 41.25 | 5 / 2 |

On breakfast boxes, local priority retained overlap on 68 and 65 of 83 logical photos, compared with 41 each for local evidence alone. Mean per-photo logical Dice reached 66.99% and 60.08%. Structural Dice reached 54.16% and 46.94%. Combined Dice reached 72.70% and 65.26%. Both logical results remain below 80%. Reversing the priority substantially improved connector logical scores, so a fixed order is unreliable across products.

Both pairs overlapped a physical defect missed by the main inspector on bottle 049. They covered 1,123 and 1,247 of 1,533 marked pixels, but their masks contained 18,623 and 19,115 pixels. Dice reached only 11.14% and 12.08%. Pair B also covered 134 of 438 damaged pixels on connector 044 with a 5,211-pixel mask. These areas could help guide a finer search. They are poor replacements on their own. The main inspector remains unchanged.

## Reproduction

The [results](profile_vote_results.txt) contain all six variants and per-alert records for local priority. The audit checks aggregate Dice arithmetic and priority invariants, then reconstructs local-priority split scores using the reference image list. It does not reconstruct the other five variants from individual images.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m profile_vote_check "$@"
python -B -m profile_audit five_fresh_42.txt profile_vote_results.txt
python -B -m unittest tests.test_profile_vote tests.test_profile_selection tests.test_spatial_profiles
```
