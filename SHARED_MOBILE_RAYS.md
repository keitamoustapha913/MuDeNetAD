# Following a part when it touches another one

The [extra part detector](SHARED_MOBILE_EXTRA.md) can recognize several distinctive ends even if two parts touch. The older length check depends on separating bright regions first. When a screw touches another part, the two regions can merge and the inspector loses a length measurement.

We taught a network to start at a likely end, look in many directions and estimate where the part stops. **The new check recovered eight and eleven logical misses without adding healthy alarms.** These results apply to the standalone mobile inventory experiment. The main inspector stayed unchanged.

## Learning from healthy bags

1. Reuse the earlier estimates of two recurring lengths, direction and end position. In healthy photos where both ends match distinct brightness peaks, each aligned crop supplies one training example. This gave 490 / 484 examples from 245 / 242 bags.
2. Sample narrow strips extending from each peak every three degrees. For each distance along a strip, use the earlier alignment to estimate whether the point falls inside the part. These are approximate training labels. No human drew a line or marked a defect.
3. Train a one-dimensional convolutional network on aligned strips, nearby directions and unrelated directions. Its nine input channels are brightness measurements across the strip. Its output estimates where along the strip the part is present.
4. At inspection time, start from the two highest scoring peaks. For each one, choose the direction with the strongest average support in the portion common to both healthy lengths. Compare support near the shorter tip and between the two expected tips.
5. For a part that ends unusually early, find the endpoint that best separates occupied and empty samples. Use the other part to estimate the expected length. When both parts match the same normal length, either could be wrong, so highlight the possible difference at both tips.

The earlier model provides the labels and can pass its mistakes on to the new model. The two-part assumption, sample spacing, width, decision thresholds and rectangular outlines are design choices. The new network estimates coverage without learning the entire inventory rule.

## Why preserve earlier warnings?

The open rule uses a midpoint of 0.5. The confident rule requires stronger evidence for a new warning, using 0.3 and 0.7 as decision boundaries. Both require average support of at least 0.6 near both starting points. On 60 healthy validation photos the open rule raised four and one warnings. The confident rule raised none. We also tried letting confident predictions replace earlier warnings except for compact inventory violations.

The following results cover all 341 test bags. Each pair shows seeds 42 and 7. A hit means there is at least one correct pixel. Pooled Dice includes healthy false positives. Mean logical Dice gives each logical defect equal weight.

| Standalone method | Logical hits / 137 | Logical Dice | Mean logical Dice | Combined Dice | Healthy alarms / 122 |
|---|---:|---:|---:|---:|---:|
| Previous inventory | 123 / 121 | 92.356 / 89.361% | 64.490 / 62.229% | 85.360 / 81.168% | 1 / 5 |
| Open, fill empty predictions | 133 / 133 | 92.299 / 89.425% | 67.947 / 67.919% | 85.307 / 81.229% | 9 / 7 |
| Confident, allow replacement | 127 / 130 | 90.158 / 85.108% | 65.380 / 66.253% | 83.189 / 77.004% | 1 / 5 |
| **Confident, fill empty predictions** | **131 / 132** | **92.376 / 89.443%** | **67.350 / 67.444%** | **85.376 / 81.243%** | **1 / 5** |

Allowing replacement improved 36 / 37 logical outlines but worsened 24 / 20. The open rule recovered the most misses with eight and two additional healthy alarms. We retained the confident rule for empty predictions because it improved both pooled and mean logical Dice in both runs without new healthy alarms. The small pooled gains reflect how few pixels these extra detections cover.

Six and five logical misses remain. A correct overlap can still be a poor outline. Structural Dice was 0.873 / 0.820%, compared with 0.875 / 0.752% before this check. The method is unsuitable for inspecting physical damage on its own. Only screw bags qualified for the earlier mobile search across the five products. Benchmark results guided development, so these comparisons do not establish generalization to new products.

## Reproduce

From the repository root with the five datasets unpacked, run

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_mobile_rays_report \
  .artifacts/cross/{screw_bag,breakfast_box} ~/Downloads/juice_bottle \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_mobile_rays.txt -
```

The [report](shared_mobile_rays.txt) lists the training example count and validation warnings for the open and confident checks. Test rows give logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean logical Dice. Scores are percentages. A repeat fit on cached grayscale photos counted annotation pixels directly on the lower-resolution prediction grid. All eight test rows and both calibration rows matched the original image run.
