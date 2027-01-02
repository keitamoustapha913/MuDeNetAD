# What if the bag contains a third long part?

The [length comparison](SHARED_MOBILE_LENGTHS.md) always picked two elongated regions. In a bag with two long screws and one short screw, it could pick a perfectly normal pair and ignore the extra screw. It could also interpret two long screws as a length mismatch and highlight only their tips.

We trained a small convolutional network to recognize a distinctive end of each part. It can find three ends even when the regions touch. **Checking the resulting matches recovered three and five logical misses without adding healthy alarms.** These figures apply to the standalone mobile experiment. The main inspector stayed unchanged.

## Learning without manual labels

1. Reuse the two lengths discovered from healthy images and the earlier model that aligns each crop in a common direction.
2. Find separated brightness peaks inside the learned container region. Use the earlier model's aligned ends to select two different peaks on confidently matched healthy pairs. This supplied 245 / 242 training bags out of 360.
3. Teach the network to recognize those selected peaks from small grayscale crops. Rotate the crops during training and average the scores from four orientations at inspection time.
4. When at least three scores are positive, take the three strongest. Compare the image around each peak with median appearances learned for both lengths, at four-degree intervals. A repeated length identifies which parts might be extra. If the two copies are interchangeable, highlight both.
5. For the checked variant, require all three matches to reach the fifth percentile of match quality on selected healthy training parts. Preserve any earlier compact inventory alarm. Otherwise a confirmed extra part can replace a broad material warning or a warning confined to the tips.

The earlier model provides imperfect training labels. The proposal count, brightness search, choice of three candidates, template spacing, rectangular outlines and quality cutoff are engineered. This experiment assumes a healthy pair and tests for one extra item. It does not learn arbitrary inventory counts.

## Results on 341 screw bags

Each pair shows seeds 42 and 7. A hit means at least one correct pixel. Pooled Dice includes healthy false positives. Mean Dice gives the same weight to each logically defective bag.

| Standalone check | Logical hits / 137 | Logical Dice | Mean logical Dice | Combined Dice | Healthy alarms / 122 |
|---|---:|---:|---:|---:|---:|
| Previous pair model | 120 / 116 | 92.087 / 89.115% | 61.001 / 58.493% | 85.091 / 80.915% | 1 / 5 |
| All three parts | 125 / 122 | 92.193 / 89.286% | 65.162 / 62.661% | 84.962 / 80.900% | 2 / 5 |
| Repeated length only | 125 / 122 | 92.387 / 89.443% | 65.709 / 63.209% | 85.258 / 81.127% | 2 / 5 |
| Checked, empty predictions only | 123 / 121 | 92.208 / 89.252% | 62.635 / 60.860% | 85.212 / 81.058% | 1 / 5 |
| Checked, allow corrections | 123 / 121 | 92.356 / 89.361% | 64.490 / 62.229% | 85.360 / 81.168% | 1 / 5 |

The unchecked repeated-length rule had the best mean logical Dice. The quality check traded two and one hits for higher combined Dice and prevented the new healthy alarm in seed 42. Neither rule raised a warning on the 60 healthy validation bags. Allowing corrections improved eight and nine logical outlines over the previous model, with none worse. Filling only empty predictions improved three and five.

The checked model still missed 14 / 16 logical defects. Structural Dice remained at 0.875 / 0.752%. It cannot serve as a general damage detector. The shared discovery procedure did not activate on the other four products. The benchmark informed development, so the results need independent confirmation on unseen photographs.

## Reproduce

Run from the repository root with the five datasets unpacked.

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_mobile_extra_report \
  .artifacts/cross/{screw_bag,breakfast_box} ~/Downloads/juice_bottle \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_mobile_extra.txt -
```

The [report](shared_mobile_extra.txt) gives the training example count, minimum match quality and healthy validation alarm counts before and after the quality check. Test rows give logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean logical Dice. Scores are percentages. Refitting on cached grayscale photos and counting annotation pixels on the prediction grid reproduced all ten test rows and both calibration rows.
