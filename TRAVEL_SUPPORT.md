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

## Learning the outermost possible locations

A second objective penalizes the most exposed training sample outside the predicted area. The network predicts the maximum of twelve affine functions. Its loss also penalizes the fraction of the foreground it accepts. Convexity allows us to evaluate the worst violation using just the vertices of each photo's sample hull. A version with unit normals keeps one learned direction in each of twelve angular sectors and puts each boundary through the furthest observed point in its direction.

| Rule | Logical Dice on bags at seed 42 | Seed 7 |
|---|---:|---:|
| Unrestricted affine functions | 94.49% | 90.61% |
| Expand by a typical component radius | 93.99% | 90.07% |
| Constrained directions | 84.74% | 84.60% |
| Add gap between two most exposed views | 85.80% | 85.64% |
| Add half a component radius | 89.93% | 89.82% |
| Add one component radius | 91.97% | 91.88% |
| Separate observed range on each axis | 94.21% | 94.14% |
| Expand both ranges by a radius | 93.29% | 93.21% |

The constrained model gave similar results across seeds. In the 60 normal validation images its tight boundaries retained 96.10% and 96.09% of the pixels assigned to recurring parts by the contour rule, while covering only 63.03% and 63.02% of the foreground. Adding one radius retained 98.51% in both runs and covered roughly 77%. Those labels approximate where parts occur. They do not measure where an absent part could have been placed. The benchmark strongly penalized the tight boundary despite its high coverage of visible parts.

The simpler control uses the smallest and largest observed rank on each axis. It allows positions combining extremes seen on separate photos. This recovered more of the usable area in both runs. The learned occupancy network still removes visible objects in every comparison.

```bash
python -B -m travel_extent_check "${ordered[@]}" | cmp - travel_extent_results.txt
python -B -m travel_extent_audit travel_review_results.txt travel_extent_results.txt
python -B -m travel_extent_check --planes "${ordered[@]}" | cmp - travel_planes_results.txt
python -B -m travel_extent_audit --planes travel_review_results.txt travel_planes_results.txt
python -B -m travel_validation "${roots[2]}" | cmp - travel_validation_results.txt
```

## Extending the observed range to nearby edges

One remaining ambiguity is how close to a wall a part can get. We estimate a typical part radius by dividing each connected part's area by the package silhouette area, taking the square root of that fraction divided by π, then taking the median across parts. In the 114 selected normal views the radius was 0.0533 in relative coordinates. If an observed range ends within that distance of the silhouette edge, the [edge rule](travel_edges.py) includes the rest of the space up to that edge. It leaves larger gaps intact.

The measured vertical range was 0.020 to 0.986 and the horizontal range was 0.020 to 0.808. The procedure retained the wider unused strip on the right. No direction or unused strip width was supplied. Using a diameter instead of a radius gave the same counts for all 48 photos in both fits.

| Pooled Dice | Seed 42 before | Seed 42 after | Seed 7 before | Seed 7 after |
|---|---:|---:|---:|---:|
| Logical on screw bags | 92.85% | 95.82% | 92.79% | 95.75% |
| Logical across five products | 92.78% | 93.76% | 92.68% | 93.66% |
| Structural across five products | 88.58% | 88.58% | 88.60% | 88.60% |
| Combined across five products | 92.36% | 93.23% | 92.28% | 93.15% |

The [paired replay](travel_edges_results.txt) improved 47 of 48 affected logical masks at each seed. On bag 113 Dice went from 93.265% to 92.680% and 93.261%. The new outline removed 648,610 and 582,250 false pixels across all affected images, while losing 172,140 and 113,394 correct pixels. Mean logical Dice on all bags rose from 88.13% to 89.23% and from 88.78% to 89.87%. All 15 pooled targets passed at both seeds. No structural or healthy prediction changed.

Use the optional [TravelInspector](travel_inspector.py) with the same scene, root and seed as the paired inspector. Its review replaces the earlier vacancy review. The initial alarm still comes from the original hybrid pipeline. The shape of a broad replacement depends on the new photo, the observed relative ranges and the trained occupancy network. Only the area of the initial warning is needed. The silhouette, component discovery and extension rules remain engineered. The method was selected with benchmark feedback and has only qualified on one product.

```bash
python -B -m travel_extent_check --edges "${ordered[@]}" | cmp - travel_edges_results.txt
python -B -m travel_extent_audit --edges travel_review_results.txt travel_edges_results.txt
python -B -m travel_repeat "${roots[2]}" travel_edges_results.txt
```

A separate fit reproduced the screw-bag report byte for byte. The [reviewer check](travel_repeat.py) also reloaded all 341 bag photos for each seed and supplied artificial masks with the saved incoming areas. Both runs selected exactly 48 replacements and matched every reported replacement triple. This checks the actual review function. It does not retrain the upstream detector or reconstruct the original pixel locations of unchanged masks.
