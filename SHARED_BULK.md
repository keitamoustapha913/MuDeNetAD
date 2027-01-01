# Separating a thick addition from a touching component

The [previous detector](SHARED_RECAST.md) outlined both a healthy pin and part of an extra object on damaged pushpin photo 049. It also missed part of the object extending outside the compartment. This accounted for 1,030 wrong pixels in each run, the largest error among the added objects.

## Measuring thickness

We use the foreground contrast threshold from the [healthy shape model](SHARED_FRAGMENTS.md). Closing small gaps with a five-pixel square lets us measure how far each foreground pixel lies from the nearest background pixel. A thin object has no pixels far from its edges.

On 96 training and 69 validation photos the maximum distance reached 10.394 pixels. Rounding the 95th percentile of the photo maxima up gave a radius of nine pixels. A proposal requires a peak above the healthy maximum. Starting at that peak we take the connected interior at least nine pixels from the background, fill its convex hull and grow it by eight pixels. This lets the outline extend across a compartment boundary without following thin touching shapes.

The unrestricted control replaces any nonempty warning with that proposal. The local control keeps the original prediction if it covers more than three typical bodies or if at most half the interior was already flagged. The complete version also keeps the original prediction when the proposed outline is no larger than a typical healthy body (683 pixels here). These checks are engineered. The normal size and thickness are learned from healthy examples.

## Results

On photo 049 the earlier mask flagged 1,613 pixels, including 895 of 1,207 annotated pixels. The replacement flagged 1,119 pixels, including 1,068 correct pixels. Missed and excess pixels together fell from 1,030 to 190. Both runs left the other 309 pushpin predictions unchanged. This corrects one outline and leaves ten damage photos completely missed. The same test photo influenced the design and both runs evaluated it. The gain needs independent confirmation.

Each pair shows seeds 42 and 7. The unrestricted replacement lost one logical hit per run. Restricting the location preserved logical performance. Without the size check the outline on damaged photo 047 shrank from 628 correct pixels to 317.

| Method | Logical Dice | Structural Dice | Combined Dice | Mean Dice per damaged photo |
|---|---:|---:|---:|---:|
| Previous | 86.731 / 86.826% | 79.668 / 79.909% | 86.629 / 86.727% | 67.769 / 68.023% |
| Unrestricted | 85.691 / 85.788% | 80.020 / 80.265% | 85.609 / 85.709% | 67.631 / 67.885% |
| Local | 86.731 / 86.826% | 80.020 / 80.265% | 86.635 / 86.733% | 67.631 / 67.885% |
| Local with size check | 86.731 / 86.826% | 80.848 / 81.095% | 86.647 / 86.745% | 68.119 / 68.373% |

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins the report refits the earlier detector stages and verifies the previous pooled scores and counts before evaluating the new masks. The other four products reuse archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_bulk_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_bulk_42.txt) · [Seed 7 report](shared_bulk_7.txt)
