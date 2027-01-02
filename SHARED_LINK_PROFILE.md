# Can the inspector predict a missing slice of a wire?

The [tip study](SHARED_LINK_TIPS.md) missed two logical connector defects and 34 / 33 physical defects. A small change in the middle of a wire can leave both ends in the right place. We tested whether neighboring sections could predict what the middle should look like.

## Learning on intact connections

The existing pair search ran on all five healthy collections. Only connectors qualified. We kept the first 96 healthy training photos and 60 healthy validation photos separate. The other four products kept their earlier predictions in this experiment.

1. Align the photo to the two discovered parts. Estimate the typical wire width from the amount of colored material between them. Both runs estimated five pixels at half resolution.
2. Estimate each wire's color from the median of the most colorful pixels in each column. Measure how strongly every pixel matches that color after removing average brightness.
3. For each column, sample the cross sections one wire width to either side. Use the average of their center positions to place all three slices. Each slice contains 21 measurements. The network gets the two outer slices and predicts the middle one. The color reference and path interpolation use the strip as a whole, so this is a local prediction task with shared preprocessing.
4. Train a network with one hidden layer of 64 units to minimize squared prediction error. Compare with averaging the two neighbors and training the same network after shuffling the target slices.
5. For each method, set the alarm limit at the largest Euclidean prediction error on healthy validation images. Highlight consecutive above-limit columns around the estimated center. Keep all earlier warnings unchanged.

## What if an extra object pulls the wire off course?

Two separate objects of a similar color can shift the estimated center into the empty space between them. We tried two corrections.

- **Local path** uses the median center over 31 columns and recomputes the center using material within two wire widths. We also tested a fixed median healthy profile in this frame.
- **Separate material** checks whether exactly one colored region spans the whole strip. If it does, highlight the other regions when their combined area exceeds both the largest healthy example and the square of the estimated width. The limit was 25 half-resolution pixels. Otherwise keep the local path check. This rule can overlook extra material that touches the wire.

For example, one test photo showed a short piece of yellow insulation below the intact yellow wire. The original network highlighted 1,672 pixels with the local path correction and missed the loose piece entirely. Separating the two regions marked 760 pixels, of which 694 overlapped the 764 annotated pixels.

## Results

The [report](shared_link_profile_results.txt) gives seeds 42 and 7 on the same 312 connector photos. A hit means at least one correctly highlighted pixel. The per-photo averages include missed defects. Pooled scores also count false positives on healthy photos.

| Method | Logical hits of 108 | Damage hits of 85 | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous tip check | 106 / 106 | 51 / 52 | 43.651 / 42.794% | 82.381 / 80.374% |
| Average neighbors | 108 / 108 | 61 / 62 | 48.190 / 47.334% | 82.295 / 80.299% |
| Shuffled targets | 108 / 108 | 60 / 61 | 49.828 / 49.126% | 82.061 / 80.090% |
| Neural prediction | 108 / 108 | 60 / 61 | 48.069 / 47.199% | 81.937 / 79.955% |
| Local path, average neighbors | 108 / 108 | 61 / 62 | 48.256 / 47.400% | 82.298 / 80.302% |
| Local path, median training profile | 107 / 107 | 60 / 61 | 50.225 / 49.369% | 82.292 / 80.307% |
| Local path, neural prediction | 108 / 108 | 60 / 61 | 47.748 / 47.222% | 82.132 / 80.156% |
| Separate material, average neighbors | 108 / 108 | 63 / 64 | 49.655 / 48.799% | 82.590 / 80.597% |
| Separate material, neural prediction | 108 / 108 | 62 / 63 | 49.147 / 48.621% | 82.668 / 80.688% |

The final neural check recovered both logical misses and 11 physical misses per run. Every changed photo gained correct pixels. Healthy alarms stayed at 0 / 2 of 119. Mean logical Dice rose from 74.325 / 74.289% to 75.264 / 75.255%. Pooled logical Dice was essentially flat at 91.390 / 91.402%. Combined Dice reached 90.934 / 90.862%.

On healthy validation slices the local network reduced average prediction error to 0.18325 / 0.18470 from 0.20251 for interpolation. This did not translate into a consistent advantage on defects. Averaging found one more damaged photo per run, and the median training profile achieved the best mean physical overlap. The separate material check helped both the neural and average predictions. We keep both comparisons. The neural version had the highest pooled structural Dice but still missed 23 / 22 damaged photos and fell short of 85%.

The original five-product inspector is unchanged. The pair search, color projection, window sizes, area rule and outline procedure are engineered. Test errors informed development. These results need independent evaluation.

## Reproduction

Use the [channel mask cache](normal_parts/shared_field_channels_cache.py) from the earlier experiments. The report checks the previous tip results before printing the new comparisons. Profile rows give width, mean validation error and maximum validation error. Changed rows give changed photos, new hits and lost hits.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -B -m normal_parts.shared_link_profile_report "${roots[@]}" | diff -u shared_link_profile_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_link_profile
```
