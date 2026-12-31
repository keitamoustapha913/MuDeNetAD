# Can normal examples determine the number of regions?

We tested three ways to select a partition of the [learned response maps](SPATIAL_PROFILES.md). The detector fits two neural networks to the same normal images. It standardizes each probe's responses across locations separately per fit and averages the two standardized maps. We group positions on the smoothed average map with two through eight clusters. Each candidate uses the same interior appearance measurements and validation rule as the earlier fixed-count detector.

- **Agreement** chooses the count whose two individual maps yield the highest adjusted Rand index. The index compares which positions stay together across the two fits and corrects for chance agreement.
- **Separation** chooses the highest mean silhouette. It measures whether each position's network responses are closer to its assigned group than the nearest alternative.
- **Smoothed separation** uses the same memberships but measures distances after spatial smoothing. On a synthetic image with two distinct areas, smoothing created intermediate responses along the boundary and this score preferred four groups. Measuring distances before smoothing recovered the two original groups.

The fixed comparison uses four groups on the same averaged map. Pair A starts the two fits with seeds 42 and 7. Pair B uses 13 and 31. Both pairs use the same probe bank and clustering initialization. These are repeated fits on a development benchmark.

## What changed when the count was learned?

Each entry below gives the number of groups selected by A and B. The last two columns give logical Dice percentages using the fixed comparison and the unsmoothed separation criterion.

| Product | Agreement | Separation | Smoothed separation | Four groups Dice | Separation Dice |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 2 / 2 | 3 / 3 | 4 / 4 | 28.69 / 24.99 | 28.16 / 27.77 |
| Breakfast box | 6 / 7 | 3 / 3 | 6 / 6 | 68.74 / 62.37 | 50.35 / 49.95 |
| Screw bag | 2 / 2 | 2 / 2 | 2 / 2 | 3.45 / 1.86 | 0.40 / 0.40 |
| Pushpins | 7 / 3 | 2 / 2 | 3 / 2 | 32.91 / 27.87 | 40.49 / 23.20 |
| Splicing connectors | 4 / 5 | 2 / 2 | 2 / 2 | 55.71 / 55.11 | 64.54 / 64.86 |

Separation chose the same count in both fits for every product. The resulting masks could still differ. On pushpins the two models raised 2 and 20 healthy alarms. On connectors the two-region partition improved both logical scores and reduced healthy alarms from 3 and 4 to 1 and 0. On boxes the three-region partition eliminated healthy alarms and reduced logical coverage. Agreement favored more groups there but caused 44 healthy pushpin alarms in A. No selection criterion reliably maximized defect localization.

The [complete records](profile_selection_results.txt) include selection scores, sizes and alert counts. Both fits reproduced every previously tested fixed, agreement and smoothed score configuration when we added the unsmoothed comparison. One interrupted process was resumed by evaluating the remaining bottle collection independently. No region count was selected from test performance.

## Reproduction

Pass the five product directories as arguments. The audit checks the chosen counts against the selection scores and reconstructs all split metrics from saved alerts and the common annotation counts. It cannot verify the exact locations of saved pixels.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m profile_selection_check "$@"
python -B -m profile_audit five_fresh_42.txt profile_selection_results.txt
python -B -m profile_audit five_fresh_42.txt spatial_profiles_results.txt
python -B -m unittest tests.test_profile_selection tests.test_spatial_profiles
```
