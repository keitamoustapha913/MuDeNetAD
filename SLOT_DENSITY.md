# How much space should a missing part occupy?

The [appearance experiment](EXPOSURE.md) left 294 logical defects without overlap in each run. There was another large source of error on pushpins. At seed 42 the spatial detector marked 77 of 91 logical images and reached the annotation on 74 of them. Across those 77 images its average precision was 72%, yet its average recall was only 15%. A small circle could point to a missing part while leaving most of its expected region unmarked.

We kept all image alarms fixed to isolate the effect of mask shape. We changed only the projection for a missing landmark in the earlier [spatial detector](normal_parts/landmark_inventory.py). Extra peaks keep their original circles. The inventory and appearance checks keep all their previous masks.

## Learning the footprint

1. Fit the existing neural landmark detector on normal training images. Use normal validation images to estimate the confidence threshold, typical locations and whether the positions are stable enough for matching.
2. Keep normal photographs with the expected number of confident peaks. Assign the peaks to their closest typical locations jointly, using each location once.
3. Draw points uniformly inside a disk around each peak. Its radius comes from the original detector. As a part moves across photographs, these disks trace the area it can occupy.
4. Train a [small network](normal_parts/slot_density.py) to distinguish these samples from points drawn uniformly across the image. Inputs are horizontal and vertical offsets from a typical position in units of the learned radius. The network shares hidden layers across positions and produces a separate score for each position.
5. For each position, set the boundary at the fifth percentile of scores on disk samples from complete normal validation photographs. We evaluate a grid spaced three pixels apart and interpolate scores to image resolution.

This gives a fixed footprint for each position. The footprint describes where a component can occur across many photographs. It does not adapt to the pose in a particular photograph. Disk sampling, assignment and the 95% coverage rule are design choices. No defect masks enter training or calibration.

## Controls

We compare the original circles with ellipses estimated from the sample covariance, rectangles scaled by the horizontal and vertical sample deviations, and circles with approximately the same area as the neural masks. Ellipses and rectangles use the same held-out coverage rule as the network. The area comparison uses the nearest pixels to each center, including ties at the boundary. All projections use the same component assignments.

## Results on real logical defects

Pairs show seeds 42 / 7. Mean Dice includes every logical image, including predictions with no overlap. Pooled Dice combines pixel counts across the logical and clean test images. These are development results for the experimental branch. The full hybrid detector is unchanged.

| Product | Original mean Dice | Neural mean Dice | Original pooled Dice | Neural pooled Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 29.66 / 29.49 | 30.96 / 30.62 | 36.49 / 34.47 | 39.60 / 37.50 |
| Breakfast box | 13.04 / 9.01 | 14.89 / 10.78 | 20.22 / 16.69 | 24.83 / 21.20 |
| Screw bag | 26.58 / 26.07 | 26.58 / 26.07 | 2.79 / 2.75 | 2.79 / 2.75 |
| Pushpins | 18.15 / 16.85 | **50.07 / 48.66** | 18.17 / 17.71 | **75.30 / 75.00** |
| Splicing connectors | 12.96 / 13.82 | 14.08 / 14.89 | 25.49 / 25.37 | 32.30 / 31.42 |

Screw bags had no fixed spatial inventory. All other products improved at both seeds. The number of clean alarms stayed at 21 / 38 of 575 and the number of logical misses stayed at 294 of 561. The network improved coverage of previously identified defects. This experiment did not recover any misses.

| Projection | Pushpin mean Dice | Pushpin pooled Dice | Five-product mean Dice | Five-product pooled Dice |
|---|---:|---:|---:|---:|
| Original circles | 18.15 / 16.85 | 18.17 / 17.71 | 21.37 / 20.56 | 19.01 / 17.97 |
| Area-matched circles | 46.97 / 44.61 | 71.40 / 69.76 | 26.81 / 25.79 | 29.49 / 28.41 |
| Ellipses | 47.77 / 44.75 | 73.69 / 70.68 | 26.97 / 25.84 | 30.57 / 29.43 |
| Rectangles | 48.23 / 45.05 | 74.90 / 71.36 | 27.12 / 26.01 | **31.41 / 30.19** |
| Neural footprints | **50.07 / 48.66** | **75.30 / 75.00** | **27.36 / 26.47** | 30.24 / 29.42 |

Scores are percentages. Larger circles account for most of the pushpin improvement. The learned shape added 3.10 / 4.05 percentage points of mean Dice over those circles. It also produced the highest mean Dice across all five products. Rectangles had the highest pooled Dice across products. No method met the 80% logical target across the full benchmark.

## What remains difficult?

Grouping pushpin images by the spatial detector's own decisions shows why the overall mean remains low. These groups describe predicted violations, not ground-truth defect categories.

| Spatial decision | Logical images | Mean neural Dice |
|---|---:|---:|
| Missing positions only | 37 / 39 | 85.9% / 86.8% |
| Missing and extra peaks | 25 / 23 | 38.0% / 30.0% |
| Extra peaks only | 15 / 14 | 28.6% / 25.2% |

The remaining 14 / 15 of 91 logical pushpin images had no spatial alarm. The next question is whether a peak outside its normal range represents a displaced component or a separate extra object. The current projection can mark both the expected and observed positions, even when only one region is anomalous.

## Reproduction

The [archive](normal_parts_slot_density_results.json) contains areas for each position, missing position indices, extra peak counts and pixel totals. The [replay](normal_parts/slot_density_results.py) checks that the original spatial alarm keys and counts match the earlier evaluation, then changes only the relevant masks. The table of spatial decisions uses the lengths of the missing position lists and the extra peak counts.

Run from the repository root in the vision environment with all five datasets unpacked.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.slot_density_check "$seed" "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.slot_density_results "$out" | cmp - normal_parts_slot_density_results.json
python -m normal_parts.slot_density_results
python -m unittest tests.test_slot_density tests.test_exposure tests.test_landmark_contrast tests.test_ray_context
```
