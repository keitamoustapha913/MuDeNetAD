# Detecting faint repeating surfaces

The [parallel edge check](SHARED_RAILS.md) found two long smooth objects. It missed a much fainter threaded object. In a small patch, brightness rose and fell at regular intervals even where the outer boundary was nearly invisible.

## What the inspector measures

The [texture check](normal_parts/shared_rhythm.py) removes gradual brightness changes and measures repetition in overlapping 32-pixel squares. A Fourier transform estimates how many cycles fit across each square and in which direction the pattern repeats. A group of neighboring patches is more convincing when their strongest frequencies and directions agree. Reversing a direction by 180 degrees represents the same axis.

The first 96 healthy training images and 60 validation images establish the strongest group seen in each frequency band inside the learned moving region. The score sums the share of spectral power at the strongest frequency across the group, weighted by agreement on direction. The cutoff is 1.5 times the largest healthy score in that band, with a minimum of 0.4. The detector only considers blank predictions.

To outline the object, the inspector starts from the group of patch centers. It follows fine texture along the estimated axis until the signal fades. If the texture extends more than one typical component width beyond the repeating section, the outline widens at that end. Width comes from the earlier length model.

The scoring rule, margins, frequency bands and widening heuristic are engineered. There are no new neural weights. This study tests a statistical source of evidence for faint surfaces, and the benchmark photos informed the design.

## Results

Both seeds now overlap 37 of 82 damaged photos, up from 35. Logical Dice remains 92.079 / 91.153%, with one healthy warning in each run. Each pair shows seeds 42 and 7.

| Outline | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 64.195 / 63.858% | 32.100 / 31.720% | 91.654 / 90.733% |
| Repeating section | 65.630 / 65.300% | 33.293 / 32.912% | 91.671 / 90.751% |
| Extend along the axis | 67.039 / 66.717% | 34.122 / 33.742% | 91.687 / 90.768% |
| Extend and widen | 67.246 / 66.926% | 34.164 / 33.783% | 91.689 / 90.770% |

Photo 067 had 24 aligned patches near six cycles per window. The completed prediction overlapped 4,560 of 4,957 defective pixels and added 529 incorrect pixels. Photo 077 had four patches near nine cycles. Its outline overlapped 1,061 of 1,197 pixels and added 448 incorrect pixels. Widening only affected the first case. These two examples provide limited evidence about transfer to other objects.

## Reproduction

The [report](normal_parts/shared_rhythm_report.py) checks for recurring moving parts in all five collections. Only screw bags qualify. Each run fits the previous inspector again, checks its pooled metrics and counts against the [parallel edge study](SHARED_RAILS.md) and evaluates all 341 bag photos. Other products retain their archived scores. Column four of active rows gives the learned width in pixels.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_rhythm_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_rhythm_42.txt) · [Seed 7 report](shared_rhythm_7.txt)
