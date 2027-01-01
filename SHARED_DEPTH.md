# Learning where to trust a surface warning

The [surface network](SHARED_SCARS.md) used a fixed circular boundary and a hand-set reduction near the edge. That assumes a centered, round item. We replaced both in the active scoring path and asked whether the new inspector can also estimate how far a warning should extend.

## Learning from good examples

The [new inspector](normal_parts/shared_depth.py) uses the same discovered items and surface classifier. For each of 288 training crops we measure distance to the nearest background in the healthy photo using the existing saturation segmentation. A small network receives only the two coordinates within a crop and learns typical depth by minimizing absolute error. The result is one average spatial prediction shared by all the crops. It cannot follow a particular item's contour. The upper quarter of predicted depths receives full weight and shallower positions receive proportionally less.

The inspector aligns predictions from four rotations. For each spatial weighting it requires a peak above the largest healthy validation response. To estimate an outline cutoff, we simulate defects on the healthy validation crops and take the tenth percentile of the unweighted network scores on edited pixels. This aims to retain 90% of synthetic positive pixels before spatial weighting. Real damage may look different. Only connected areas near a strong peak qualify. Existing warnings from before the surface check are preserved.

## Controls

We compare the earlier circle with the median healthy depth and the network estimate. Each alternative is tested with the old half-peak-limit cutoff and the synthetic cutoff. The report calls the median with synthetic calibration **calibrated** and the network with synthetic calibration **complete**. Pairs show seeds 42 and 7.

| Method | Structural Dice | Mean Dice per damaged photo | Hits out of 90 | Healthy alarms out of 102 |
|---|---:|---:|---:|---:|
| Prior | 87.678 / 87.043% | 44.713 / 39.666% | 53 / 46 | 1 / 3 |
| Median | 87.677 / 87.041% | 44.692 / 39.643% | 53 / 46 | 1 / 3 |
| Network | 87.675 / 87.042% | 44.671 / 39.648% | 53 / 46 | 1 / 3 |
| Calibrated | 87.678 / 87.057% | 44.815 / 39.814% | 53 / 46 | 1 / 3 |
| Complete | 87.677 / 87.057% | 44.803 / 39.808% | 53 / 46 | 1 / 3 |

Both calibrated versions slightly improved average Dice per damaged photo. The median was marginally better in both runs. The evidence supports calibrating the outline on simulated changes. It shows no advantage for a neural spatial estimate over a median here. The neural version remains an experiment in replacing fixed geometry. It changed pooled structural Dice by −0.001 and +0.014 percentage points. Neither method recovered any additional missed photos.

In a separate comparison of the prototype masks, the wider neural outlines added 628 correct and 851 incorrect pixels in seed 42, and 790 correct and 564 incorrect pixels in seed 7. A wider outline can reduce precision. The earlier segmentation, crop selection, weighting percentile and coverage target remain engineered. Benchmark feedback informed development.

## Reproduction

The [report](normal_parts/shared_depth_report.py) checks for recurring sets in all five healthy collections, verifies the previous scores and repeats the comparison on all 275 breakfast boxes. Only that collection qualifies. Other scores are carried forward. The active rows report 288 training crops.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_depth_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_depth_42.txt) · [Seed 7 report](shared_depth_7.txt)
