# Finding areas that expect similar material

The [dense region model](DENSE_REGIONS.md) still left 45 and 42 of 83 logical breakfast boxes without a prediction. Several missed boxes contained familiar foods in unusual quantities. Each individual cell could look normal even if a whole compartment contained too much of one food.

## What the network tells us

We sampled 128 cells from healthy training photographs. For each cell, we asked the [position network](dense_compatibility.py) how well that appearance fit **every** position. The resulting 128 scores describe what the network expects at a position. We smoothed these scores and clustered positions with similar expectations. We used four clusters as an exploratory choice across all five products. No coordinates or product names were specified. A group can include disconnected areas.

On normal training images we measured the distribution of color and texture within each group using means, standard deviations and three quantiles. We scored departures from that distribution with a regularized Mahalanobis distance and used the largest healthy validation distance in each group as its threshold. An alarm marks the full group. The core variant measures only cells farther from the boundary than 30% of that group's maximum interior distance. The raw comparison clusters standardized mean image features directly, without using network responses. This remains a hybrid experiment.

## Results

All entries are pooled Dice percentages. The single raw control and both neural starts used identical core settings.

| Product | Raw logical | Neural logical 42 / 7 | Raw structural | Neural structural 42 / 7 | Neural healthy alarms 42 / 7 |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 39.06 | 34.16 / 29.80 | 7.20 | 13.93 / 7.17 | 7 / 8 |
| Breakfast box | 59.27 | 63.81 / 70.26 | 48.53 | 45.02 / 53.83 | 1 / 1 |
| Screw bag | 2.82 | 2.84 / 4.39 | 2.25 | 1.72 / 1.46 | 21 / 24 |
| Pushpins | 36.02 | 23.08 / 27.86 | 0.26 | 0.23 / 0.15 | 22 / 11 |
| Splicing connectors | 35.08 | 48.52 / 47.67 | 2.73 | 9.57 / 7.38 | 5 / 3 |

On breakfast boxes the neural core models touched 63 and 58 logical defects, compared with 38 and 41 in the dense region experiment. If every alerted image had perfect localization and all healthy false alarms disappeared, their logical ceilings would reach 89.76% and 86.05%. This makes outline quality worth investigating again. However, each improved only four logical outlines over the seed 42 main inspector. The seed 7 model had higher pooled Dice despite touching fewer defects. With the whole region used for measurement, the seed 7 model reached 68 logical images and raised no healthy alerts but scored 62.83% pooled logical Dice.

The [complete records](spatial_profiles_results.txt) include all six configurations per product and pixel counts for every alert. We checked all 90 split summaries by reconstructing empty predictions from the [baseline image list](five_fresh_42.txt). One process exited with status 143 after emitting its final record. A separate successful rerun of all three collections reproduced those records exactly. Use `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m spatial_profiles_check "$@"` with the five product directories and `python -B -m unittest tests.test_spatial_profiles`.
