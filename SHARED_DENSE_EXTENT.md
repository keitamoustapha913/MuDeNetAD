# Where does each long part stop?

The [length classifier](SHARED_DENSE_SPANS.md) learns which of two normal sizes each part resembles. A screw shorter than both sizes can still receive a plausible label. To catch that case we ask a different question at each position along a possible part. Does the object still appear to be there?

The [endpoint experiment](normal_parts/shared_dense_extent.py) reuses the [strip network](SHARED_MOBILE_RAYS.md) with the 78 healthy sets automatically aligned by the experimental inspector. Both runs provide 156 provisional directions and lengths. No defect masks are used to train the network.

## From a brightness peak to a warning

- From each likely end, sample 120 directions at three-degree intervals. A small convolutional network reads nine bands of brightness and predicts which positions along each strip contain part of the object.
- Choose the direction with the strongest support over the section common to both learned lengths. Compare support before and after the usual short endpoint. For a part ending unusually early, choose the cutoff that best separates occupied and empty samples.
- If the two parts appear to have the same normal length, highlight the interval between the two learned tips on each. For an unusually short part, use its companion to estimate the intended length and mark the missing interval.
- Only inspect photos on which the earlier experimental model made no prediction. This preserves earlier hits as well as earlier mistakes.

The direct decision uses an occupancy cutoff of 0.5. Calibration tests margins from zero to 0.5 in steps of 0.05, accepting the first margin that avoids all endpoint warnings on the 96 fit and 60 validation photos. A larger margin requires stronger evidence of absent or present material. The margins were 0.10 and 0.25.

## What changed on the 341 test bags?

Each pair shows [seed 42](shared_dense_extent_42.txt) and [seed 7](shared_dense_extent_7.txt). A hit requires at least one correctly highlighted pixel. Dice measures how well the full outline fits.

| Check | Logical hits / 137 | Mean logical Dice per photo | Pooled logical Dice | Healthy alarms / 122 |
|---|---:|---:|---:|---:|
| Previous length and count checks | 97 / 103 | 60.510 / 63.335% | 92.897 / 92.759% | 0 / 2 |
| Direct endpoints | 131 / 128 | 77.743 / 74.058% | 93.166 / 92.849% | 3 / 6 |
| Calibrated endpoints | 130 / 117 | 77.349 / 70.236% | 93.186 / 92.856% | 1 / 2 |

| Check | Physical hits / 82 | Mean structural Dice per photo | Pooled structural Dice | Pooled combined Dice |
|---|---:|---:|---:|---:|
| Previous length and count checks | 36 / 34 | 27.613 / 25.078% | 38.314 / 26.912% | 92.011 / 91.251% |
| Direct endpoints | 38 / 34 | 28.583 / 25.078% | 36.974 / 25.986% | 92.235 / 91.313% |
| Calibrated endpoints | 38 / 34 | 28.583 / 25.078% | 37.475 / 26.729% | 92.254 / 91.334% |

Calibration removed two and four healthy alarms relative to the direct decision. It also lost one and eleven logical hits. The second run's first validation photo still triggered an early-ending warning at a margin of 0.20. No duplicate-length warning was responsible for raising either margin. An exploratory replay leaving the duplicate-length margin at zero recovered seven additional logical hits in the second run, at the cost of two more healthy alarms. In the first run it added one healthy alarm without recovering a logical hit.

**The logical and combined pooled scores exceed 80%, but individual outlines and physical localization remain weak.** Missing items with large annotations dominate pooled Dice. The paired interpretation, angle grid and decision rules remain engineered. The same benchmark informed development. The main inspector is unchanged, and the other four products did not pass the earlier mobile inventory check.

## Reproduce

```bash
for seed in 42 7
do
  python -m normal_parts.shared_dense_extent "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
python -m unittest tests.test_shared_dense_extent
```

## Replay the calibrated masks

The [exporter](normal_parts/shared_dense_archive.py) saves the calibrated predictions during a full refit. Each row gives the product, seed, relative test path and packed pixels in row order. Only the screw bags passed the inventory check. The two archives contain 341 masks each, including empty predictions. Use fresh output filenames.

```bash
for seed in 42 7; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_dense_archive "$seed" "/tmp/extent_$seed.txt.xz" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```
