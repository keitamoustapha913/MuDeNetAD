# Finding both copies when the inventory is wrong

In screw bag 056, the [earlier inspector](SHARED_OCCUPANCY_STRIP.md) highlighted 6,070 pixels in the first run. Only 79 overlapped the actual problem. This counted as a hit, even though Dice was just 1.21%. Across 137 logical defects the first run had only four complete misses. Fixing those four perfectly could add at most 2.92 points to the mean of 76.30%. Improving outlines on partially detected defects was necessary to reach 80%.

## What the inspector learns

The [new check](normal_parts/shared_repeat_pose.py) uses the first 96 healthy training photos and 60 healthy validation photos. A normal bag typically contains two elongated parts of different lengths. The previous stages discover these lengths and learn templates. Fitting only the beginning of each part can point the inspector along a nearby object, so we now fit the full short and long templates separately at each proposed head.

The inspector measures the strength of the repeating surface texture near the start and in the region that only a longer part should occupy. It also compares brightness, variation and template fit. A small network groups unordered pairs so the number of items in each group stays consistent across healthy photos. It learns from 79 and 70 qualifying pairs in runs 42 and 7. The group with the stronger recurring texture in the extension is identified as the longer one.

An apparent third object can be a second view of a screw the inspector already counted. We check that the paths remain separated and that the repeating texture continues nearly to the usual shorter endpoint. The network must be more confident than on comparable healthy conflicts and exceed 0.999 on every item. The threshold is a design choice. It does not imply a calibrated probability of correctness.

The outline depends on the type of conflict.

- With two copies of one length, either item could be the replacement. Highlight the difference between the two usual lengths on both.
- With a full set plus an extra item, highlight both members of the duplicated group.

We estimate the center of the thread pattern in consecutive sections and fit a straight line through them. This corrects small angle errors that would otherwise grow toward the tip. A qualifying decision can replace an existing warning. Other predictions pass through unchanged.

## Results on the same 341 bags

Each pair shows seeds 42 and 7. A hit requires at least one correct pixel.

| Decision | Mean logical Dice per photo | Pooled logical Dice | Logical hits out of 137 | Structural Dice | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|---:|
| Previous | 76.303 / 74.238% | 92.573 / 91.652% | 133 / 128 | 85.139 / 85.218% | 1 / 1 |
| Simple texture threshold | 82.319 / 80.507% | 92.942 / 92.039% | 133 / 129 | 82.400 / 83.799% | 2 / 1 |
| Neural decision without path and texture checks | 79.947 / 78.297% | 91.727 / 91.450% | 134 / 130 | 70.289 / 66.077% | 7 / 11 |
| Neural decision before centerline correction | 81.885 / 79.936% | 92.952 / 91.997% | 134 / 130 | 85.139 / 85.218% | 1 / 1 |
| **Complete** | **83.068 / 81.019%** | **93.020 / 92.059%** | **134 / 130** | **85.139 / 85.218%** | **1 / 1** |

The simple control labels a part long when its relative extension texture exceeds 0.25. It uses the same path checks and centerline correction. Neither that control nor the unchecked network maintained the 85% structural target. Combined Dice rose from 92.429 / 91.526% to 92.868 / 91.926% with the complete check.

The first run improved 39 logical photos and worsened three. The second improved 40 and worsened one. Photo 034 fell from 89.70% to 88.22% in both. On photo 056 Dice rose from 1.21 / 51.16% to 90.60 / 90.77%. Photo 032 went from zero overlap to 87.80 / 88.50%. The second run also recovered 021. No healthy or physical prediction changed in the final decision.

The shape search, frequency ranges, two length hypotheses, confidence filter and conflict outlines still involve hand-designed rules. Benchmark feedback informed development. This demonstrates progress on the existing photos. A blind evaluation is still needed.

## Reproduction

Run in the existing vision environment from the repository root.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_repeat_pose_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

The [report](normal_parts/shared_repeat_pose_report.py) checks for recurring moving parts in all five healthy collections. Only screw bags qualify. The other four products retain their archived scores. The command refits the earlier inspector. For the archived runs we reused the earlier pairing model's saved part measurements and masks, ran the subsequent stages, and checked baseline counts and scores against the preceding report.

A separate check replayed the stored competing poses and compared every result pixel for pixel with the inspector running on the original images from the cached pairing predictions. All 341 masks matched for each seed.

The [seed 42](shared_repeat_pose_42.txt) and [seed 7](shared_repeat_pose_7.txt) reports list logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Recomputed rows append mean structural Dice, misplaced physical warnings and mean logical Dice. The pair and extra controls apply only one of the two conflict types. The joint row applies both.
