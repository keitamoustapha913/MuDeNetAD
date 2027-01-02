# Finding a break between two normal ends

The [pair relationship study](SHARED_PATCH_RELATION.md) checked how much material connects a pair and where it attaches. The remaining 11 / 10 logical connector misses were small. A wire can have the right color, endpoints and almost the right total area while stopping briefly in the middle or shifting sideways. We examined continuity along the connection.

## Learn from intact examples

The earlier discovery and relationship checks run on the five collections. Only connectors qualify. Keep any existing warning, including surface warnings. Check the middle 80% of the gap between two discovered parts when the earlier detector is silent.

1. Estimate the link color from the image. Subtract the average of its three channels and project each pixel onto this color direction. Select responses above 35% of the typical response on colorful link pixels. A uniform change in brightness contributes zero to this projection.
2. For each cross section, measure the number of matching pixels, their average position across the link and their spread. Estimate the typical width from healthy training sections. Interpolate through empty sections to place the outline.
3. An isolated match far from the wire can strongly displace the average. One healthy example produced an apparent jump of more than 11 pixels. In the corrected version, remove matches farther than twice the photo's median section count from that section's median position, with a minimum radius of two pixels.
4. Edit copies of healthy training measurements. Delete short intervals, displace the remaining path after a cut, or increase the amount and spread of material over an interval to simulate an overlap. The edited locations provide training labels. The displacement task labels just the two sections at the transition.
5. Train a classifier with 32 hidden units on measurements at the current section and at distances of one pixel and one typical width. Each version sets its threshold to the maximum score on healthy training and validation sections. The two corrected networks use gaps and shifts, or gaps, shifts and overlaps. Combine their warnings and require at least two adjacent positive sections. Highlight pixels within one typical width of the path.

The controls use missing material, a jump in the center, or excess width. They use the same calibration and outline procedure. The geometric combination uses all three checks on the corrected measurements. We also evaluate it with the adjacency requirement.

## Results

Pairs show seeds 42 and 7 on the same 312 connector photos. Mean Dice gives each defective photo equal weight, including missed cases. A hit requires one or more correctly highlighted pixels.

| Method | Logical hits of 108 | Mean logical Dice | Physical hits of 85 | Mean structural Dice | Healthy alarms of 119 |
|---|---:|---:|---:|---:|---:|
| Previous relationship detector | 97 / 98 | 62.421 / 62.370% | 52 / 52 | 27.231 / 27.961% | 3 / 4 |
| Low pixel count | 105 / 106 | 67.739 / 67.649% | 60 / 61 | 31.597 / 32.893% | 4 / 5 |
| Network trained on erasures | 105 / 106 | 67.662 / 67.579% | 60 / 61 | 31.223 / 32.557% | 4 / 5 |
| Network trained on gaps and shifts | 99 / 99 | 63.276 / 63.032% | 53 / 53 | 27.422 / 28.152% | 3 / 4 |
| Same training after filtering stray matches | 108 / 108 | 68.345 / 68.198% | 61 / 62 | 31.757 / 33.087% | 4 / 6 |
| Also simulate overlaps | 107 / 107 | 68.876 / 68.384% | 58 / 59 | 29.384 / 30.664% | 5 / 6 |
| Corrected geometric checks | 108 / 108 | 69.657 / 68.899% | 60 / 61 | 31.615 / 32.912% | 7 / 7 |
| Geometric checks with adjacent support | 107 / 107 | 69.230 / 68.472% | 60 / 61 | 31.449 / 32.746% | 3 / 4 |
| Both corrected networks with adjacent support | 108 / 108 | 69.510 / 68.995% | 61 / 62 | 31.757 / 33.087% | 5 / 5 |

Filtering stray matches made the largest difference for the network trained on gaps and shifts. It went from 99 hits in each run to **108 of 108**. The simpler geometric checks also reached 108, with seven healthy alarms per run. Requiring adjacent support reduced their false alarms to the previous level but lost one logical hit in each run. The two corrected networks with adjacent support retained all logical hits and found one more damaged photo per run than those geometric checks. They flagged two and one additional healthy photos compared with the previous detector.

The combined neural check recovered 11 / 10 logical and 9 / 10 physical misses without losing earlier hits. The mean per-photo gains were larger than the pooled gains because the recovered logical defects were small. The [full report](shared_patch_continuity_results.txt) includes all controls.

| Pooled Dice | Previous | Combined neural check |
|---|---:|---:|
| Logical | 87.156 / 87.043% | 87.181 / 87.067% |
| Structural | 38.653 / 38.765% | 38.804 / 38.942% |
| Combined | 83.446 / 83.401% | 83.471 / 83.425% |

The previous full-frame convention still heavily influences pooled logical and combined Dice. Physical localization remains weak. The new check missed every defective pixel in 24 / 23 of the 85 damaged photos. It also skips photos with any existing warning, so it can overlook another defect.

Keeping the other four categories unchanged gives **428 / 427 logical hits of 561**, **209 / 218 physical hits of 432** and **42 / 35 healthy alarms of 575** for the standalone experiment. The main inspector is unchanged. The models trained on healthy images and simulated changes. The feature design, corruption types and filtering choices were informed by benchmark failures. These results need independent evaluation.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_MMAP_THRESHOLD_=8388608
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_continuity \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_continuity_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_continuity tests.test_shared_patch_relation
```

Fresh training on five collections produced four inactive lines and 66 connector rows. The connector rows matched a replay with separately generated body and surface predictions. A separate OpenCV recount using the same continuity models matched hits and both Dice measures for all 66 rows. All 40 lines shared with the initial experiment were unchanged.
