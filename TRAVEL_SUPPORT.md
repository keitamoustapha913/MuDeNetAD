# Learning where moving parts can go

The [occupancy correction](VACANT_AREA.md) still fits a rectangular frame and estimates its unused margin. We tested whether normal examples alone could teach a replacement how far parts can travel. The upstream inspector still supplies the initial alarm. Only the replacement outline is independent of the fitted frame.

## Position relative to a moving package

We extract a foreground silhouette from contrast with the image border. Each pixel receives two coordinates, its fractional progress through foreground on its row and on its column. These ranks ignore empty borders. A normal part supplies positive locations from its discovered contour. Uniformly sampled foreground pixels supply a reference distribution. The same procedure runs on all five products. Only screw bags have enough automatically discovered examples of this mobile inventory.

A small classifier learns to distinguish those two distributions. We reserve every fourth complete training view for calibration. A cutoff of zero in the table denotes the minimum score on sampled calibration positives. The remaining cutoffs discard the lowest scoring fraction of these points. We remove occupied objects using the previous neural model.

For each photo, the replacement only runs when the existing alert covers more of the image than the largest fraction occupied by all the detected parts in any complete training example. This limit was 5.17%. The decision uses the incoming pixel count. Replay can therefore evaluate every photo without rebuilding the original mask. It selected 48 logical warnings per seed. The conditional experiment separately refitted the network and matched all overlapping count triples for the 47 and 46 earlier warnings.

## Why frequency alone failed

| Method | Screw-bag logical Dice at seed 42 | Seed 7 |
|---|---:|---:|
| Original integrated inspector | 92.85% | 92.79% |
| Entire silhouette minus visible parts | 86.36% | 86.90% |
| Minimum calibration score | 88.72% | 89.28% |
| Discard 0.1% | 83.87% | 84.55% |
| Discard 1% | 66.99% | 66.87% |
| Discard 5% | 55.81% | 55.52% |

Most positive pixels occurred near the center. A density threshold cut off rare but possible locations, particularly near the edges. At seed 42 even the minimum cutoff reduced Dice on all 48 photos. This experimental model stays outside the integrated inspector.

## Reproduction

Use the five roots from [the paired run](PAIRED_LIVE.md) in bottle, breakfast, bag, tray and connector order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ordered=("${roots[2]}" "${roots[0]}" "${roots[4]}" "${roots[1]}" "${roots[3]}")
python -B -m travel_support_check "${ordered[@]}" | cmp - travel_support_results.txt
python -B -m travel_review_check "${ordered[@]}" | cmp - travel_review_results.txt
python -B -m travel_audit travel_support_results.txt travel_review_results.txt
```
