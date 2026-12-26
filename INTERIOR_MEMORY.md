# Finding defects when the first inspection finds nothing

On damaged breakfast box 036, transparent tape changes the texture on the fruit. The earlier detector found none of the 6,525 affected pixels. We now compare small patches near learned landmarks against a collection of normal examples, only when all earlier checks marked nothing.

## How the check works

The same neural network that finds component centers for counting locates the regions to inspect. We sample every eighth feature inside the learned radius in each training image. Features describe color, contrast with surrounding material and variation in two neighborhoods. We normalize each feature by its training spread and measure the average squared distance to three nearby normal examples using approximate nearest neighbors.

A misplaced landmark can bring unrelated material into the search. We restrict inspection to locations near a component center in more than 5% of normal training images. We take a local median before averaging distances so isolated unusual patches have less influence. The selected average covers seven by seven feature cells. A warning must exceed the 95th percentile of the strongest responses on normal validation images. We include connected pixels exceeding half that threshold.

The landmark network and reference collection use normal images. The feature choice, spatial support rule and smoothing are engineered. We compared the alternatives on the development benchmark.

## What changed?

The following comparisons use the [component interior detector](CORE_SURFACE.md) as the starting point. Each pair shows seeds 42 and 7, in that order. The table holds the averaging window, validation percentile and growth rule fixed.

| Search region and smoothing | Structural Dice | Complete misses out of 90 | False alarms out of 102 |
|---|---:|---:|---:|
| Previous | 85.89 / 85.83% | 41 / 44 | 2 / 4 |
| All detected components | 85.56 / 85.58% | 40 / 40 | 3 / 7 |
| Locations observed at least once | 85.99 / 85.75% | 40 / 40 | 2 / 7 |
| Locations observed in over 5% of training photos | 85.99 / 85.93% | 40 / 40 | 2 / 6 |
| Same locations with median smoothing | 86.04 / 86.00% | 38 / 38 | 2 / 4 |

For the tape example, the new masks overlapped 4,100 and 4,295 annotated pixels. Mean structural Dice per damaged box rose to 41.70% and 41.78%. Both main runs stayed above 85% pooled structural Dice after dropping any single photograph. Only about 65% of 5,000 resampled sets passed. Large defects still dominate the pooled result.

A third initialization, seed 13, recovered five additional damaged boxes while adding one false alarm. Structural Dice rose from 84.46% to 84.51%. Mean structural Dice rose from 36.07% to 39.67%. There were still 39 complete misses. This run fell short of the target.

Fresh integrated fits reproduced the route and three per-image pixel counts across all 825 evaluations. The check compares counts, so it cannot establish that two masks with equal counts have identical shapes.

## Reproduction

From the repository root, set ROOT to the dataset directory and OUT to an existing output directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7 13; do
    python -m normal_parts.interior_memory_check "$ROOT" "$seed" "$OUT/$seed.json.xz" --support --common --robust
    mkdir -p "$OUT/full"
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT/full" --memory
done
python -m unittest tests.test_interior_memory
python -m normal_parts.memory_results --live normal_parts_memory_live.json.xz
```

For the controls, remove the last flag, then the last two flags, then all three. The stage archive groups these outputs under median, common, restricted and open for each main seed. Seed 13 has a separate stage archive for the selected method. The live archive groups the full inspector outputs by seed. The last command checks the committed evidence.
