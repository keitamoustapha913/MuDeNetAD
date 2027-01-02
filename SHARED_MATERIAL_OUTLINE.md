# How much of a compartment should the inspector mark?

On breakfast box 004 the inspector marked 51,632 pixels in the first run. It covered all 13,863 pixels of the foreign object, plus 37,769 healthy pixels. This was the largest physical outline error on any breakfast box in that run. The same broad warning was also used for logical defects where the mix of ingredients was wrong.

A missing ingredient can affect the whole mixture. A foreign object can affect just a small part of it. We tested whether healthy variation could distinguish the two situations and help draw a better outline.

## What the model learns

The [review](normal_parts/shared_material_outline.py) uses the first 96 healthy training photos and the healthy validation split. It follows the [component recheck](SHARED_POSE_RECHECK.md) in the evaluation. The same procedure ran on all five products. Only breakfast boxes supplied multiple regions with the large local variation and stable average appearance expected of loose materials.

1. Refit the [region discovery network](SHARED_BLENDS.md). Use its regions as automatic training labels for the [material classifier](normal_parts/shared_grain.py). The classifier receives measurements of color and texture, without ingredient names. It predicts a probability for each discovered region and background.
2. Reconsider only predictions that exactly match one loose-material region expanded by five cells, as in the earlier mixture check. Keep the existing warning if the average probability of the expected material inside that region falls below its lowest healthy value. This protects warnings about wholesale substitutions and empty compartments.
3. For familiar mixtures, average the expected material probability in nine by nine neighborhoods. Keep locations within the warning where that average exceeds the first percentile of healthy validation values inside the region. This trims the outline around visible material. A comparison uses equal probability across classes as a fixed threshold.
4. Separately measure how much the three color channels vary over five by five cells. Mark unusually smooth locations below the training region's 0.5th percentile. A connected patch must exceed the largest such patch in any healthy training or validation photo. Expand qualifying patches by two cells to account for the measurement window, staying within the original warning.
5. The combined method prefers the unusual patch when present and otherwise uses the learned material outline. A blank proposal leaves the earlier mask intact.

The networks learn the regions and their appearance. The eligibility rules, window sizes, percentiles and choice between the two outlines are engineered. We inspected benchmark errors and compared settings on these photos. A blind test is still needed.

## Results on 275 breakfast boxes

Each pair shows seeds 42 and 7. Pooled scores include healthy false positives. Mean scores give each defective photo of that type equal weight.

| Method | Logical Dice | Mean logical Dice | Structural Dice | Mean structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Previous | 88.813 / 87.362% | 83.369 / 81.299% | 89.113 / 88.998% | 71.116 / 68.846% | 88.898 / 87.755% |
| Equal probability cutoff | 89.435 / 88.199% | 84.170 / 82.338% | 89.252 / 89.176% | 71.152 / 68.890% | 89.406 / 88.439% |
| Learned boundary | 89.419 / 88.096% | 84.144 / 82.203% | 89.188 / 89.088% | 71.135 / 68.868% | 89.379 / 88.339% |
| Smooth patch alone | 88.813 / 87.362% | 83.369 / 81.299% | 90.193 / 90.153% | 71.678 / 69.428% | 89.151 / 88.020% |
| **Combined** | **89.419 / 88.096%** | **84.144 / 82.203%** | **90.193 / 90.153%** | **71.678 / 69.428%** | **89.617 / 88.587%** |

The equal probability cutoff gave slightly better average logical scores. It worsened one logical photo in the first run. We selected the learned boundary for the combined review because it improved 18 / 19 logical photos without worsening any in either run. All 83 logical hits remained, along with 83 / 82 physical hits and one healthy alarm per run.

**One photo accounts for the entire physical gain.** On box 004 the smooth patch covered 451 / 453 grid cells before expansion. The healthy maximum was 58 in both runs. The new warning kept 12,594 / 12,613 correct pixels and included only 654 / 667 incorrect pixels. Dice rose from 42.33 / 40.64% to 92.91 / 92.94%. It lost some correct boundary pixels and missed no additional photos. A large smooth patch could also be legitimate on another product.

This review cannot recover missed defects. The other four products kept their previous predictions. All 15 pooled thresholds remain satisfied, while mean physical Dice remains below 85% for every product.

## Reproduction

The [report](shared_material_outline.txt) rebuilds the alignment, component recheck and material review on the [frozen earlier predictions](SHARED_PALETTE_REFINE.md#reproduction). All ten prior metric rows match the previous study. A separate calculation using refitted region masks, cached neural probabilities, SciPy connected components and cached annotations reproduced all 32 breakfast-box rows.

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_material_outline_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_material_outline.txt -
```

Material rows give class index, minimum support, learned boundary threshold, smoothness threshold and maximum healthy patch area. Score rows list logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice. Change rows count logical gains, logical regressions, physical gains and physical regressions. For live use, attach the review to the preceding inspector with `Inspector.attach(base, images, valid, seed)`.
