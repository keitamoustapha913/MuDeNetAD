# Learning what belongs at each location

The [previous texture filter](SHARED_TEXTURE_CONSISTENCY.md) excluded every annotated damage pixel on pushpins and splicing connectors before scoring. A different warning threshold could never recover those pixels. This study asks whether every location can be inspected using an expectation learned from healthy photos.

Imagine a bright patch in the corner of a tray. If that corner is usually dark, the patch is surprising. If shiny parts move through that corner regularly, the same brightness could be ordinary. The system needs to estimate both the typical appearance and how widely it varies.

## What changes in the comparison?

All methods see the same 40 measurements of color, contrast and fine texture at every point on a 160 by 110 grid. They use the first 96 healthy training photos of each product and a separate model per product. The algorithm receives no product names, part coordinates or anomaly annotations. The input photo is resized to 640 by 440, so a grid step corresponds to four pixels in this resized image.

* **Global** learns one mean and variance per measurement across the product. A patch gets the same score wherever it occurs.
* **Local** stores separate means and variances for every grid point. This tests how much the coordinates alone help.
* **Neural** takes the two normalized coordinates and sine and cosine functions of them. Two hidden layers of 96 units predict 40 expected measurements and 40 variances. We train this network twice, with seeds 42 and 7.

The [network](normal_parts/shared_coordinate_field.py) minimizes Gaussian negative log likelihood. The expected squared error at each point is the observed variance plus the squared difference between the observed and predicted means. This lets training use summaries of normal images. A small variance floor prevents division by zero. The predicted means and variances are stored for inference.

Each method scores a patch by averaging squared deviations divided by the expected variances. All healthy validation images set a 99th percentile cutoff per method. Join nearby cells above that cutoff and sum their excess scores by connected region. The strongest region must beat the largest such score on healthy validation images. Only that region is highlighted. No area is excluded in advance. The feature definitions, cutoff rule and region grouping remain hand-designed.

## Do the models recognize misplaced observations?

The [placement test](normal_parts/shared_coordinate_field_probe.py) chooses 256 pairs of locations per healthy validation photo at each of three distances. For each pair we compare the total score at the original locations with the score after exchanging the two feature vectors. This avoids giving the detector an artificial cut edge. Each tie earns half a point. The global control must tie because the two observations are identical across the two arrangements.

The test measures whether the model prefers the original arrangement. It does not show that the model recognizes whole components or that it can distinguish two valid arrangements. The pairs share photos and some locations. The validation images also set warning limits for the separate real-defect experiment. The placement comparison uses raw scores before those limits.

A [second comparison](shared_coordinate_field_variable.txt) keeps only pairs where both locations varied more than the median grid point over the healthy training photos. This reduces easy comparisons with static backgrounds without using annotations. Some background can still vary. The table shows how often the original arrangement was preferred for swaps 32 grid cells apart. The global control scored 50% throughout.

| Product | Neural, all pairs | Neural, variable pairs | Local table, variable pairs |
|---|---:|---:|---:|
| Juice bottle | 90.205 / 90.307% | 94.090 / 93.919% | 94.724% |
| Breakfast box | 90.392 / 90.360% | 84.262 / 83.962% | 86.175% |
| Screw bag | 82.396 / 82.734% | 77.070 / 77.327% | 77.259% |
| Pushpins | 79.019 / 78.986% | 65.521 / 65.630% | 69.616% |
| Splicing connectors | 79.694 / 80.020% | 80.327 / 80.941% | 79.769% |

The neural model retained a preference for the original placement on every collection. On pushpins the drop was about 13 percentage points. The local table often did just as well or better. Strong performance on synthetic swaps does not imply reliable localization on real defects.

## Real test photos

The table shows pooled Dice as percentages. Each neural pair gives seeds 42 and 7. A photo counts as a hit if the mask covers at least one annotated pixel. The test set includes 561 logical defects, 432 physical defects and 575 healthy products.

| Product | Global logical | Local logical | Neural logical | Global structural | Neural structural |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 0.561 | 11.273 | 8.247 / 8.824 | 3.033 | 4.161 / 4.236 |
| Breakfast box | 2.098 | 51.430 | 56.096 / 55.727 | 0.000 | 5.863 / 5.632 |
| Screw bag | 0.000 | 0.000 | 0.119 / 0.000 | 12.835 | 1.304 / 1.400 |
| Pushpins | 0.577 | 0.066 | 0.578 / 0.570 | 6.788 | 1.547 / 1.394 |
| Splicing connectors | 0.000 | 3.114 | 1.190 / 1.187 | 0.000 | 0.000 / 0.000 |

| Product | Global logical hits | Neural logical hits | Global physical hits | Neural physical hits | Healthy alarms, global to neural |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 9 | 21 / 21 | 3 | 3 / 3 | 3 to 0 / 0 |
| Breakfast box | 6 | 33 / 32 | 0 | 3 / 3 | 11 to 0 / 0 |
| Screw bag | 1 | 2 / 0 | 9 | 1 / 1 | 0 to 1 / 1 |
| Pushpins | 6 | 8 / 8 | 14 | 1 / 1 | 44 to 0 / 0 |
| Splicing connectors | 0 | 2 / 2 | 0 | 0 / 0 | 13 to 0 / 0 |
| **Total** | **22** | **66 / 63** | **26** | **8 / 8** | **71 to 1 / 1** |

Breakfast boxes gave the clearest gain. Both networks kept all six global logical hits and found 27 / 26 more. The local table already reached 51.430% logical Dice, so most of the gain came from knowing the position. On juice bottles the local table beat both networks. The 21 neural logical hits there shared no photos with the nine global hits.

There is a substantial cost. Each network lost 13 of the global physical hits on pushpins and eight on bags. Both missed every damaged connector despite scoring the full image. The largest healthy region used for calibration can suppress smaller warnings. A useful next experiment is to compare candidate regions before and after that decision to distinguish poor ranking from overly strict calibration. The previous unrestricted joint model found 73 / 68 physical defects by itself. This new field cannot replace it.

These are standalone, retrospective results. None of the [main inspector scores](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results) changed. Fixed image coordinates do not account for objects that move freely. The model still needs component identities and relationships to reason about missing or exchanged parts.

## Reproduction

Run from the repository root with the five product folders in the order shown.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/pushpins .artifacts/five/splicing_connectors)
python -B -m normal_parts.shared_coordinate_field_report verify "${roots[@]}"
python -B -m normal_parts.shared_coordinate_field_probe verify "${roots[@]}"
python -B -m normal_parts.shared_coordinate_field_probe verify --variable "${roots[@]}"
```

[Evaluation rows](shared_coordinate_field_results.txt) list product, method, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice per damaged photo. Calibration rows give the cell cutoff and region limit. Overlap rows compare a method with the global control, counting hits by both, only the method, only the control, and neither. [Placement rows](shared_coordinate_field_probe.txt) give product, method, distance in grid cells, wins, ties, pair count and percentage with half credit for ties.
