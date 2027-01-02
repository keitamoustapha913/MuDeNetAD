# Following a connection when its color changes

The [repeated section experiment](SHARED_PART_ROWS.md) improved the two ends of a connector. It left two gaps in how the standalone model inspects the material between them. A short interruption can disappear in the average thickness. A white wire and an empty space both contain very few strongly colored pixels. The old missing-link warning can highlight most of the gap even when only a thin wire has changed color.

## Two checks learned from healthy photos

We rerun pair discovery on all five collections. Only connectors qualify. We align a strip between the two discovered centers, using their measured sizes to avoid most of each end. All measurements use half resolution.

**Short interruptions.** Look for consecutive columns without strongly colored pixels, with visible material on both sides. Require at least half the columns to contain color. The longest such gap in 96 training and 60 validation photos was four pixels. For longer gaps, interpolate between the two visible sides and highlight a band using the median training thickness, 5.13 pixels.

**Unexpected material.** Sample 128 pixels from the interior of the colorful path and 128 from the surrounding area in each eligible healthy training strip. These automatic labels teach a network with 24 hidden units to recognize the path using only grayscale gradients and intensity variation in two neighborhoods. We compare this with shuffled training labels and a simple preference for low local intensity variation.

A dynamic program finds the highest scoring continuous route. It may move sideways one pixel per column with a penalty of 0.1. We require its mean score to reach the lowest healthy score. Along that route we compare median color with the closest training example. The alarm threshold is 1.5 times the largest healthy validation distance. If the route is convincing but the color is unfamiliar, highlight the route at the learned thickness.

The combined method prioritizes a local interruption over a whole path warning. Other cases retain the average section model. The two-part assumption, alignment, sampling, route constraints and alarm rules are engineered. Test failures informed this standalone experiment. The main inspector is unchanged.

## What improved?

Each pair shows seeds 42 and 7 on the same 312 connector photos. A hit means at least one correct pixel. Pooled scores include healthy false positives.

| Check added to section model | Logical Dice | Logical hits of 108 | Structural Dice | Physical hits of 85 | Combined Dice | Healthy alarms of 119 |
|---|---:|---:|---:|---:|---:|---:|
| None | 87.265 / 87.285% | 84 / 84 | 59.665 / 58.661% | 33 / 34 | 85.540 / 85.509% | 0 / 1 |
| Local gaps | 87.301 / 87.321% | 92 / 92 | 59.721 / 58.715% | 37 / 38 | 85.584 / 85.554% | 0 / 1 |
| Smooth path | 84.525 / 84.544% | 85 / 85 | 75.400 / 74.178% | 35 / 36 | 84.053 / 84.025% | 0 / 1 |
| Shuffled labels | 86.981 / 87.257% | 84 / 84 | 60.120 / 58.405% | 35 / 35 | 85.462 / 85.476% | 5 / 2 |
| Learned path | 87.265 / 87.285% | 84 / 84 | 75.219 / 73.512% | 34 / 36 | 86.659 / 86.604% | 0 / 1 |
| Local gaps and learned path | 87.301 / 87.321% | 92 / 92 | 75.370 / 73.657% | 38 / 40 | 86.705 / 86.650% | 0 / 1 |

The gap check accounts for all eight additional logical hits per run and four physical hits. Small gaps have little weight in pooled logical Dice. Mean logical Dice per defective photo rose from 54.385 / 54.476% to 60.196 / 60.286%. Mean structural Dice rose from 26.988 / 26.918% to 33.514 / 33.549%.

The learned path accounts for most of the pooled structural gain, largely through better outlines. Smoothness alone scored slightly higher on physical damage but reduced logical Dice and mean logical Dice. Shuffling labels weakened the path check. We prefer the combination that preserved previous logical hits and improved mean logical localization. It still missed 16 logical and 47 / 45 physical defects. Neither run met the 85% structural target.

## Reproduction

The [saved report](shared_link_trace_results.txt) uses the [previous conventions](SHARED_PART_ROWS.md#reproduce). Calibration rows list band width, largest healthy gap, minimum path score and maximum allowed color distance. Changed rows compare with the average section baseline. The report retains archived scores for the four collections where the healthy pair search did not activate. The benchmark remains retrospective.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_link_trace_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_link_trace_results.txt -
```
