# Can the inspector see which part of an object broke?

The [standalone inventory experiment](SHARED_MOBILE_DAMAGE.md) sometimes highlighted half a bag when only a small part was broken. We checked whether searching for more objects would help.

In the first run, seven damaged bags had warnings larger than 100,000 pixels. In five of them, a top-four match already lay within one patch radius of the center of the annotated damage. Looking at eight matches brought that count to six. We measured distance on the 320 by 220 image using the mean coordinates of cells touching the annotation and the learned 13-pixel patch radius. This is a rough check of location. It cannot confirm object identity. We used the annotations for diagnosis and evaluation only.

## What changed

Imagine a bright metal edge photographed in shadow. Comparing brightness directly can make the whole piece look damaged. We tried two ways to judge each part in its own lighting.

1. **Brightness.** Rescale each patch so its 95th percentile intensity is 220, clipping at 255. Retrain the earlier neural network on partially erased examples and ask it to outline damage.
2. **Texture.** Measure the difference between the lightest and darkest pixels in each three by three neighborhood. Rescale the 90th percentile to 200 per patch. Learn the low end of normal contrast at each position from the 360 healthy training photos. Mark unusually smooth areas where detail usually appears.

For texture, the expected value is the 10th percentile. We require it to exceed 25 and the observed value to fall more than 15 below it. To avoid interpreting smooth background as a broken part, the match must score at least as high as the 99th percentile of the first surplus match in training. These criteria are hand-designed. The part locations, number, patch size and normal reference come from the photos.

Each check triggers when its marked area exceeds its largest area across 360 training and 60 validation photos. If either triggers on a part, the combined method includes both outlines on that part. It replaces the previous warning only when it has a new outline. A comparison also keeps overlapping prior warnings up to four times the new area.

## Results

Pairs show seeds 42 and 7 on the same 82 physically damaged bags. Mean Dice gives every damaged bag equal weight. Pooled Dice includes healthy false positives.

| Method | Pooled structural Dice | Mean structural Dice | Physical hits | Improved photos | Worse photos |
|---|---:|---:|---:|---:|---:|
| Previous warnings | 1.309 / 1.346% | 5.087 / 6.724% | 14 / 16 | — | — |
| Brightness | 1.445 / 1.470% | 6.027 / 7.717% | 14 / 16 | 3 / 3 | 2 / 1 |
| Texture | 1.633 / 1.428% | 7.720 / 8.736% | 16 / 18 | 5 / 4 | 3 / 4 |
| **Both outlines** | **1.890 / 1.625%** | **8.854 / 9.715%** | **16 / 18** | **8 / 8** | **0 / 0** |
| Also retain small overlapping warnings | 1.909 / 1.645% | 8.831 / 9.571% | 16 / 18 | 7 / 7 | 1 / 1 |

Texture contributed the two additional hits in each run. Adding the neural outline improved mean Dice further. We favor both outlines because retaining the earlier pixels hurt one photo per run despite slightly higher pooled scores. Logical Dice stayed at 92.482 / 89.531%, with 131 / 132 hits out of 137 and 1 / 5 healthy alarms out of 122. Combined Dice rose from 85.495 / 82.812% to 87.080 / 83.572%.

Warnings above 100,000 pixels fell from seven in both runs to five and six. Most physical defects still went undetected. The search activated only on screw bags. The [main inspector](FIVE_PRODUCT_PROGRESS.md) is unchanged. This benchmark guided development and cannot establish generalization.

## Reproduce

From the repository root with the five datasets unpacked, run

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_mobile_visibility_report \
  .artifacts/cross/{screw_bag,breakfast_box} ~/Downloads/juice_bottle \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_mobile_visibility.txt -
```

The [report](shared_mobile_visibility.txt) lists logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean logical Dice. Scores are percentages. A repeat fit on cached grayscale photos counted annotation pixels on the prediction grid and reproduced all ten test rows.
