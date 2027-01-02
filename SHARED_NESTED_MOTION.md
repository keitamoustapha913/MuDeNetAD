# Learning whether a picture moved inside its label

A bottle can have the correct fruit picture on the correct label and still be defective. In photos 036 through 045 the fruit moved inside its frame. The [previous inspector](SHARED_SURFACE_PRESENCE.md) returned a blank mask on all ten in both runs. The print comparison could follow the picture itself, hiding the movement we needed to measure.

## Learning the relationship

1. Reuse the [appearance groups](SHARED_VARIANTS.md), [moving parts](SHARED_PLACEMENTS.md) and [aligned print templates](SHARED_IMPRINT.md). Require exactly one learned printed component with multiple appearances. In the variation across its templates, look for a connected area enclosed by the print. Only bottles qualified.
2. Locate that detail and the rest of the print separately using normalized correlation on local brightness changes. Exclude a six-pixel margin around the detail when finding the frame. Let the detail search reach the edge of the crop even if the whole template would extend beyond it.
3. Learn from 96 healthy training pairs. The network sees horizontal and vertical separation and the two match strengths. During training we also pair a detail with a frame drawn independently from the healthy set. These shuffled pairs sometimes coincide. A network with 24 hidden units learns to distinguish the two sources over 400 updates.
4. Use the highest score on healthy training and validation pairs as the raw limit. For the calibrated check, include one-pixel changes in each direction and require each match strength to reach its healthy minimum. This accounts for uncertainty when a correlation peak falls between two pixels.
5. For a displacement, mark the detail in its expected and observed positions. Estimate its shape from the convex hull of strong local contrast within the discovered detail area. A separate wider search checks whether the entire print moved beyond its healthy position range. In that case mark the typical and observed rectangles. Prefer the smaller warning if both checks fire. Preserve existing nonempty predictions.

## Why measure match strength?

On most healthy examples the two offsets agreed within two pixels. Two weak frame matches in the training set produced separations of 10.44 and 19.03 pixels. The ten actual shifts measured about 18 to 21 pixels. Even the largest normal separation was therefore a poor cutoff.

We compared direct distance with distance multiplied by both match strengths. Each used its maximum healthy value. The weighted rule matched the calibrated network on these bottles. The evidence supports separating the two locations and accounting for match quality. It does not show a unique advantage for neural scoring.

## Results on 330 bottles

Pairs show seeds 42 and 7. A hit means at least one correct pixel. Mean logical Dice gives each logical photo equal weight.

| Check | Logical hits of 142 | Logical Dice | Mean logical Dice | Healthy alarms of 94 |
|---|---:|---:|---:|---:|
| Previous | 120 / 118 | 86.141 / 85.411% | 71.985 / 70.737% | 6 / 6 |
| Distance | 126 / 124 | 86.292 / 85.562% | 75.100 / 73.852% | 6 / 6 |
| Weighted distance | 130 / 128 | 86.331 / 85.602% | 77.750 / 76.502% | 6 / 6 |
| Raw network | 131 / 129 | 86.342 / 85.629% | 77.931 / 76.683% | 8 / 7 |
| Calibrated network, expected location | 130 / 128 | 86.267 / 85.537% | 76.689 / 75.441% | 6 / 6 |
| Calibrated network, both locations | 130 / 128 | 86.331 / 85.602% | 77.750 / 76.502% | 6 / 6 |
| Whole print alone | 124 / 122 | 85.864 / 85.144% | 72.935 / 71.687% | 6 / 6 |
| **Both locations and whole print** | **131 / 129** | **86.522 / 85.793%** | **78.302 / 77.054%** | **6 / 6** |

The joint decision changed only the ten shifted pictures and one displaced label in both runs. On photo 036 it marked 2,465 pixels including 1,900 of 1,948 annotated pixels. On photo 057 the wider search marked 20,009 pixels including 15,073 of 18,498 annotated pixels. Combined Dice rose from 86.191 / 85.544% to 86.523 / 85.877%. Structural Dice remained 86.327 / 85.819%.

All remaining 11 / 13 logical misses involve incorrect fill levels. One of these in the second run already had a warning in the wrong place. The inspector still uses engineered templates, masks, match limits and conflict resolution. Benchmark failures guided development. Both runs share the same photos, so this is a retrospective result.

## Reproduction

Run in the existing vision environment from the repository root.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_nested_motion_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

The command refits the previous inspector for eligible products. During development we regenerated bottle masks at the [last stage that changed them](SHARED_CONTRAST.md) and checked their counts and scores against the previous shared report. We separately replayed the decision on stored matches and recounted pixels. The other four products carry forward their archived scores after checking eligibility on healthy photos.

The [seed 42](shared_nested_motion_42.txt) and [seed 7](shared_nested_motion_7.txt) reports list logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Recomputed rows append mean structural Dice, misplaced physical warnings and mean logical Dice.
