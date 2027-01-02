# Which end of the part is too long or too short?

A healthy bag often contains a long screw and a shorter one. Two long screws can have plenty of visible material, so the [previous shortage check](SHARED_MOBILE_REMAINDER.md) can miss the mismatch. A short screw can also trigger a broad shortage warning when only its tip needs attention.

We trained a small network to recognize elongated parts from healthy examples, then compared their lengths as a pair. **Logical hits rose from 66 to 120 and from 65 to 116 out of 137 bags.** The new check flagged one additional healthy bag in both runs. These are results for the standalone mobile inventory experiment. The main inspector stays unchanged.

## Learning the two lengths

1. Reuse the earlier mobile search and its estimated container boundary. Cover the strongest compact matches and find connected bright regions in what remains.
2. Fit a rotated rectangle around each elongated region. Look for two distinct peaks in the histogram of lengths. Require both to occur together in more than half of healthy training images. The peaks were **57 and 83 pixels** in images resized to a 320 pixel long edge.
3. Rotate and rescale each proposed part into the same frame. Compare each crop with its reflection. Repeatedly align the asymmetric ends using the average difference across training crops. This gives a common direction for measuring deviations.
4. Use candidates close to either recurring length as positive examples and distant candidates as negatives. Ignore the uncertain band. Train a neural classifier on the aligned crops with their lengths normalized. The classifier sees appearance and can accept unusual lengths at inspection time. These automatically generated labels can contain mistakes.
5. Keep the two highest scoring eligible candidates if both have nonnegative neural scores. If both resemble the same length, either one could be wrong. Mark the difference between observed and expected extents at both free ends. For an unusually short candidate, use its partner to infer which length is missing.

The two-length assumption, proposal filters, orientation convention, class boundaries and warning thickness are design choices. No part coordinates or numerical target lengths are supplied. The search ran across all five products. Only screw bags qualified for the earlier moving-part stage. Benchmark feedback informed this development study.

## Comparison on 341 bags

Each pair shows seeds 42 and 7. Pooled Dice includes healthy false positives. Mean Dice gives every logically defective bag equal weight. A hit requires at least one correct pixel.

| Standalone method | Logical hits / 137 | Logical Dice | Mean logical Dice | Combined Dice | Healthy alarms / 122 |
|---|---:|---:|---:|---:|---:|
| Previous inventory and shortage check | 66 / 65 | 88.628 / 88.266% | 39.781 / 39.414% | 82.260 / 80.341% | 0 / 4 |
| Closest lengths | 116 / 117 | 90.732 / 88.623% | 58.826 / 58.053% | 83.748 / 80.290% | 15 / 19 |
| Calibrated closest lengths | 66 / 65 | 88.628 / 88.266% | 39.781 / 39.414% | 82.260 / 80.341% | 0 / 4 |
| Neural check only on empty predictions | 120 / 116 | 88.798 / 88.452% | 59.765 / 58.674% | 82.407 / 80.526% | 1 / 5 |
| Neural check can replace broad shortage warnings | 120 / 116 | 92.087 / 89.115% | 61.001 / 58.493% | 85.091 / 80.915% | 1 / 5 |

The closest-length control selects the two proposals closest to either recurring length. It triggered on six of 60 healthy validation bags. The neural check triggered on zero. The calibrated length control uses the worse of the two match distances and requires a strictly better match than every warning on healthy validation bags. A healthy false alarm already had an exact length match, so this control could never trigger. Length alone could not distinguish that false match.

The new check preserves warnings from the compact inventory. Allowing it to replace broad material warnings improved pooled overlap in both runs but slightly reduced mean logical overlap compared with filling empty predictions in seed 7. Compared with the previous inventory and shortage check, it improved 59 / 53 logical outlines and worsened one in each run.

The detector still misses 17 / 21 logical defects. Structural Dice is only 0.875 / 0.752%. Touching parts can form one connected region, so no complete pair reaches the classifier. A useful next test would compare separate proposals for touching items with the current connected regions.

## Reproduce

From the repository root with the five datasets unpacked, run

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_mobile_lengths_report \
  .artifacts/cross/{screw_bag,breakfast_box} ~/Downloads/juice_bottle \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_mobile_lengths.txt -
```

The [report](shared_mobile_lengths.txt) lists the two discovered lengths, the validation limit on negative match distance and the validation alarms for the length and neural checks. Test rows give logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean logical Dice. Scores are percentages.

A second fit on cached grayscale photos counted annotation pixels directly on the lower-resolution prediction grid. All ten test rows and both validation rows matched the original image run.
