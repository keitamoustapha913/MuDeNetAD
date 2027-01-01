# Finding unusually long parallel edges

The [opening detector](SHARED_APERTURE.md) recovered four foreign objects with visible holes. Two of the largest remaining misses had smooth, elongated surfaces. Their reflections produced long straight edges inside the object. A single edge also occurs along packaging and on normal shafts, so length alone is ambiguous.

## What was measured?

The [parallel edge check](normal_parts/shared_rails.py) reuses the region learned from moving parts and the typical width from the [length model](SHARED_LENGTHS.md). It excludes line midpoints within one width of the region boundary. It pairs nearly parallel edges with opposing brightness transitions and measures how far they run alongside each other.

The longest overlap in the first 96 healthy training images and 60 validation images was 137.59 pixels. The cutoff adds one pixel. The two missed objects had overlaps of 158.75 and 151.13 pixels. The check only fills empty predictions.

The strongest pair often traces a reflection inside the object. To estimate the sides, the detector aligns the longer edge horizontally and measures the median brightness across the central portion. It searches outward on both sides until brightness approaches the local background. It also follows the central reflection past each end until the signal weakens. The output is a rectangle, so tapered tips and wider heads remain approximate.

The region, width and cutoff come from healthy examples. The line search, pairing criteria, brightness thresholds and rectangular outline are engineered. This experiment adds a statistical check to the hybrid pipeline.

## Results

Each pair shows seeds 42 and 7. Both runs now locate some damage in 35 of 82 photos. Logical Dice remains 92.079 / 91.153%, with one healthy warning in each run.

| Outline | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 59.901 / 59.540% | 29.931 / 29.551% | 91.605 / 90.684% |
| Between edges | 61.503 / 61.150% | 31.244 / 30.864% | 91.623 / 90.703% |
| Estimated sides | 63.517 / 63.176% | 31.958 / 31.577% | 91.646 / 90.725% |
| Estimated sides and ends | 64.195 / 63.858% | 32.100 / 31.720% | 91.654 / 90.733% |

Both runs changed only photos 062 and 064 in a direct comparison. The first outline covered 5,149 of 5,876 annotated pixels with 181 extra pixels. The second covered 1,960 of 2,151 with 450 extra pixels. These observations informed the design. Repeated evaluation on this benchmark cannot establish generalization to unseen products.

## Reproduction

The [report](normal_parts/shared_rails_report.py) checks for recurring moving parts on all five collections. Only screw bags qualify. Each run fits the previous inspector again, checks its scores and counts against the [opening study](SHARED_APERTURE.md) and evaluates 341 bag photos. Other products retain their archived scores. Column four of active rows gives the learned cutoff in pixels.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_rails_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_rails_42.txt) · [Seed 7 report](shared_rails_7.txt)
