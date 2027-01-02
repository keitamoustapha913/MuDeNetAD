# Which long lines belong to the packaging?

A printed stripe on a healthy bag can be longer than a metal part inside it. The [parallel edge detector](normal_parts/shared_rails.py) measures the length over which two edges run alongside each other. When we kept every line, the largest healthy measurement was 345 pixels. Two unfamiliar objects spanned only 159 and 151 pixels. Neither could trigger a warning.

## Learning which lines to ignore

The [position network](normal_parts/shared_dense_lines.py) gets the midpoint and direction of each pair of edges. Reversing the direction gives the same input. It sees equal numbers of real examples from 96 healthy training photos and random examples placed anywhere in the image at any angle. It learns where a particular direction appears more often than chance would suggest.

When the network favors the real class, we leave the line out of the length check. This can suppress any common position and direction, including real defects that coincide with familiar markings. The network has no label for printing or metal.

We estimate scale from the median diameter of the largest detected opening in each healthy training photo. Here that was 31 pixels. After filtering, we set the warning limit one pixel above the largest remaining overlap in training and 60 healthy validation photos. The limit fell to 138.59 pixels. The existing brightness check follows each flagged line to estimate the sides and ends and replaces the previous outline on that photo.

## What changed?

The [report](shared_dense_lines.txt) compares both training seeds, 42 and 7, on the same 341 bags using the [archived rim predictions](SHARED_DENSE_RIM.md). No other product passed the earlier inventory check. The main five-product inspector is unchanged.

| Method | Physical hits out of 82 | Mean structural Dice | Pooled structural Dice | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous or all lines | 53 / 50 | 45.092 / 42.531% | 62.834 / 57.360% | 1 / 2 |
| Count recurring lines | 55 / 52 | 47.185 / 44.625% | 65.996 / 60.419% | 1 / 2 |
| Network, permissive | 53 / 50 | 45.092 / 42.531% | 60.044 / 46.936% | 2 / 8 |
| Network, equal odds | 55 / 52 | 47.185 / 44.625% | 65.996 / 60.419% | 1 / 2 |

The simple comparison drops lines matching at least 10% of training photos by orientation and distance from the line. It made exactly the same two replacements as the network on damaged bags 062 and 064. The network removes the need to specify those matching tolerances. We have no evidence of an accuracy advantage over counting.

Keeping lines until the real-class score reached 0.99 let some printed stripes through. Healthy alarms increased and the second run lost three logical hits. Using equal odds kept all previous logical hits (130 / 117 of 137) and raised pooled combined Dice to 92.644 / 92.169%. The experimental inspector still misses 27 / 30 damaged bags. The line proposal and outline rules are engineered, and development used feedback from this benchmark.

## Reproduce

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/vision/bin/python -B \
  -m normal_parts.shared_dense_lines_report .artifacts/cross/screw_bag \
  42 shared_dense_rim_42.txt.xz 7 shared_dense_rim_7.txt.xz
```
