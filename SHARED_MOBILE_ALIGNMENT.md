# How accurately does the warning follow the part?

The [directional network](SHARED_MOBILE_RAYS.md) found part of 131 and 132 of 137 logical defects on screw bags. Yet its mean logical Dice was about 67%. A small error in the angle of a long part can move a warning several pixels away from the actual tip. In the first run, the 24 short-part examples numbered 089 through 112 averaged about 45% overlap. Only three of those were complete misses.

We tested a local correction for tip outlines. **Combining the original warning with a better aligned estimate raised mean logical Dice to 72.008 / 71.376%.** The number of logical hits and healthy alarms stayed the same. This experiment is separate from the main inspector.

## How it works

The same neural network estimates the starting point and direction as before. We revisit warnings from the paired length check and the directional network. We leave warnings about compact parts, extra items and shortages of material alone. The procedure selected 73 / 71 of the 341 test bags, including any healthy and damaged bags that triggered those tip checks.

1. Reuse the median appearance of healthy parts aligned by length and orientation. The two recurring lengths measured 57 and 83 pixels at the working resolution.
2. Consider a shorter candidate by applying the same length ratio again. Rounding to the sampling grid gives 40 pixels. This is a design assumption. The network did not discover a third healthy length.
3. Starting from each predicted direction, search within nine degrees and four pixels of the predicted origin. Compare the image with each candidate. Subtract the average brightness across each cross section to reduce sensitivity to lighting. Choose the pose with the strongest normalized match for each candidate and then the length with the strongest match.
4. Use the existing pair rule to outline the extra or missing extent. If the new estimate explains the pair as healthy, keep the earlier warning. Otherwise combine both outlines.

The search range, sampling grid, candidate extrapolation and combination rule are engineered. This improves the use of earlier neural estimates without training another network.

## Comparison on the same bags

Each pair shows seeds 42 and 7. Pooled Dice includes healthy false positives. Mean logical Dice gives each logical defect equal weight. The last two columns count logical photos whose Dice changed compared with the earlier predictions.

| Method | Logical Dice | Mean logical Dice | Combined Dice | Better | Worse |
|---|---:|---:|---:|---:|---:|
| Earlier predictions | 92.376 / 89.443% | 67.350 / 67.444% | 85.376 / 81.243% | — | — |
| Widen by one pixel | 92.293 / 89.372% | 68.156 / 68.128% | 85.295 / 81.183% | 46 / 44 | 17 / 17 |
| Combine at original pose | 92.279 / 89.433% | 68.479 / 69.196% | 85.303 / 81.227% | 28 / 31 | 20 / 15 |
| Replace if outlines touch | 92.597 / 89.600% | 71.864 / 70.483% | 85.585 / 81.384% | 41 / 34 | 13 / 19 |
| **Combine after alignment** | **92.482 / 89.531%** | **72.008 / 71.376%** | **85.488 / 81.341%** | **51 / 47** | **5 / 8** |

Replacing overlapping outlines produced the best pooled scores. Combining them produced the highest mean logical Dice in both runs and worsened fewer individual outlines. We favor combining them for the next experiment because the aim here is consistency across individual products. The fixed-pose comparison uses the same candidate lengths and the same combination rule. Searching for the local pose added 3.529 / 2.180 percentage points of mean logical Dice over that comparison.

Combining preserves every earlier pixel, so an incorrect extension can reduce precision. All variants kept 131 / 132 logical hits and 1 / 5 healthy alarms out of 122 healthy bags. Structural Dice changed from 0.873 / 0.820% to 0.967 / 0.818%. This standalone inventory system still performs poorly on physical damage. The mobile search did not activate on the other four products. The benchmark informed development and cannot establish generalization.

## Reproduce

From the repository root with the five datasets unpacked, run

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_mobile_alignment_report \
  .artifacts/cross/{screw_bag,breakfast_box} ~/Downloads/juice_bottle \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_mobile_alignment.txt -
```

The [report](shared_mobile_alignment.txt) gives the candidate lengths and selected photo count. Test rows give logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean logical Dice. Scores are percentages. A repeat fit on cached grayscale photos counted annotation pixels on the prediction grid and reproduced both selection rows and all ten test rows.
