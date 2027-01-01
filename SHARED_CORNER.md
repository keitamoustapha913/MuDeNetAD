# How much of a torn corner is missing?

On two damaged bags the detector highlighted exposed background but stopped inside the tear. Healthy products shift slightly between photos. The region that they always cover is smaller than the outline of an individual bag. That conservative estimate loses pixels near the edges.

The [corner correction](normal_parts/shared_corner.py) requires a previous warning overlapping exposed background at a corner. It estimates the two intact edges from the adjoining 50 scan lines on each side. It measures the slope of the tear at a quarter, half and three quarters of its longer span. The median slope extends the warning toward the intact edges. The correction can enlarge an existing warning but cannot recover a completely missed photo.

## What changed?

| Structural photo | True pixels | Correct pixels before | Correct pixels after | Extra incorrect pixels |
|---|---:|---:|---:|---:|
| 005 | 1,780 | 1,346 | 1,673 | 88 |
| 007 | 4,156 | 2,381 | 3,578 | 71 |

These were the only changed predictions in both runs. Together they added 1,524 correctly highlighted pixels and 159 incorrect pixels. Choosing a single measurement instead of the median also cleared 85% in these runs.

| Estimate | Structural Dice, seed 42 | Seed 7 |
|---|---:|---:|
| [Previous](SHARED_UNUSUAL.md) | 84.572% | 84.653% |
| Quarter | 85.126% | 85.206% |
| Three quarters | 85.063% | 85.143% |
| Median | 85.139% | 85.218% |

Both runs still miss nine of 82 damaged bags and 37 of 137 logical defects. One of 122 healthy bags triggers an alarm. The margin over the target is small and depends on two photos. The straight edges, diagonal shape and distance limits are engineered assumptions. We inspected benchmark failures during development. A blind test is needed to assess generalization.

## Reproduction

The [report](normal_parts/shared_corner_report.py) checks for a stable outline using healthy images from each collection. Only screw bags qualify. It refits the earlier inspector, checks its pooled metrics and counts against the previous report, and evaluates all 341 bag photos. Other products retain their archived scores. Column four of active rows counts training edge profiles.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_corner_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_corner_42.txt) · [Seed 7 report](shared_corner_7.txt)
