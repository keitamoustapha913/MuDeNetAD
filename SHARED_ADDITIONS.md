# Separating foreign material from an intact neighbor

After [fragment completion](SHARED_FRAGMENTS.md), 20 pushpin photos containing additional objects accounted for more than half of all incorrect pixels on damaged examples. On photo 047, a warning covered the extra yellow piece and much of a healthy pin next to it. On photo 050, a different warning covered just 27 of 1,380 annotated pixels on a metal object.

## Finding training examples

We adapt the [earlier insertion experiment](SHARED_INSERT.md) to the regions discovered by the transferred encoder and the normal component shape learned during fragment completion. No divider coordinates or expected number of compartments are supplied.

For each learned territory we take the largest connected interior. Using its full bounding rectangle sometimes included a divider near a corner. We keep the span of rows and columns reaching 70% of the maximum interior coverage along that axis. We trim a further 2.5% of the shorter dimension from each edge.

## Two ways of separating additions

The network learns from 64 × 64 crops taken from every third healthy training image in the 96-image reference set. The shared insertion simulator pastes textured rectangles and ellipses, sometimes with a hole, and leaves a quarter of the batch intact. A convolutional network predicts the added pixels after subtraction of a median background.

The sum of probabilities selects a crop and must exceed every healthy validation score. At least 70% of the typical colored area must remain outside the proposed addition. An earlier warning more than twice the proposed area is preserved. Connected foreground can extend the proposal by up to half its area.

The shape comparison looks in the region with the most high-contrast color. We match the median healthy body at five-degree intervals and remove its footprint. We measure the largest remaining colored piece and draw its convex hull, the outline a stretched rubber band would make around it. The first version sometimes removed the wrong object and kept a short remnant. The final version requires a piece at least twice as long as it is wide. It also checks separate colored pieces larger than half the typical body area when at least 70% of a typical body remains elsewhere in the crop. A separate piece wins if it fills more of its hull.

The piece must exceed the healthy validation maximum and fill over 80% of the hull. The earlier warning must cover between one and three times the hull area. When these conditions hold, the shape comparison takes precedence.

Both checks can replace an earlier warning, which risks losing a concurrent defect. The crop selection, shape search and decision thresholds are engineered. We used benchmark error analysis to choose the approach. This is a retrospective study.

## Pushpin results

Pairs show seeds 42 and 7. Both single-method controls use the same earlier predictions. The network control includes the connected foreground and size checks.

| Method | Logical Dice | Structural Dice | Combined Dice | Damage hits out of 81 | Mean damage Dice per photo | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|---:|---:|
| Previous inspector | 86.731 / 86.826% | 55.671 / 55.737% | 86.324 / 86.418% | 46 / 45 | 38.542 / 38.884% | 5 / 6 |
| Network review | 86.731 / 86.826% | 64.605 / 66.164% | 86.414 / 86.533% | 46 / 46 | 41.814 / 43.715% | 5 / 6 |
| Shape comparison | 86.731 / 86.826% | 61.592 / 61.759% | 86.434 / 86.529% | 46 / 45 | 41.361 / 41.735% | 5 / 6 |
| Both without the shape safeguard | 86.708 / 86.803% | 69.659 / 71.413% | 86.482 / 86.599% | 46 / 46 | 44.090 / 46.067% | 5 / 6 |
| Both with the shape safeguard | 86.731 / 86.826% | 70.834 / 73.895% | 86.524 / 86.656% | 46 / 47 | 44.633 / 47.274% | 5 / 6 |

The first combination reduced logical Dice by 0.023 percentage points in each run. The added shape check restored the previous logical predictions and corrected photo 053. In the second run that photo went from zero overlap with the unguarded combination to 590 correct pixels in a 596-pixel outline. All 91 logical cases retained overlap.

The greatest gains came from better outlines. Among photos 045 through 064, the number of incorrectly marked or missed pixels fell from 14,839 / 14,887 to 6,230 / 4,672. The final 16 photos, covering fine extension damage, still had no overlap in either run. The 85% structural target remains unmet.

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins we rerun the previous fragment detector and check its prior scores and counts before evaluating the new masks. The other four products reuse their archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_additions_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_additions_42.txt) · [Seed 7 report](shared_additions_7.txt)
