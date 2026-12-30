# Can similar healthy patches reveal missed damage?

The [conditional texture model](SITE_MATERIAL_FLOW.md) still left many damaged breakfast boxes without a warning. A second question is whether any healthy patch in the same kind of material actually resembles the observed patch.

The [reference comparison](normal_parts/site_material_memory.py) uses the same discovered regions and 18 texture and color measurements. It only inspects empty predictions. This preserves existing logical and structural masks, including incorrect ones.

## Learning a reference

1. Divide the 88 sampled healthy boxes into four groups of 22, taking every fourth example with different starting offsets. No training image belongs to two groups.
2. Within each material and the background, scale each feature by its standard deviation in the group. OpenCV FLANN uses two randomized trees and 16 search checks to find three approximate nearest neighbors. The score is the square root of the mean squared distance.
3. Smooth over three by three patches. Exclude a two-step margin inside each region. Divide by the highest response for that region and group on the same 62 healthy validation boxes. The four groups share calibration data.
4. Compare the first group, a three-of-four vote and a unanimous vote. Each group must exceed its threshold at the same location. The unanimous score is the smallest of four normalized scores. Resize to image resolution and follow connected pixels above 65% of the peak around responses exceeding 99% of it.

The four-way split, distance metric, erosion and outline thresholds are design choices. We considered multiple settings using the development benchmark. This control uses patch comparisons alongside the neural network. It does not show that the network learned the comparison rules.

## Results

Pairs give seeds 42 and 7. We chose unanimity because it recovered six damaged boxes in each run without increasing healthy alarms. A single group located more defects but flagged more healthy photos, and the majority rule also added false alarms. All three comparisons kept overlap on all 83 logical photos.

| Reference policy | Pooled structural Dice (%) | Mean structural Dice (%) | Damaged boxes with overlap / 90 | Healthy alarms / 102 |
|---|---:|---:|---:|---:|
| Previous material detector | 85.665 / 85.685 | 31.259 / 27.566 | 43 / 37 | 3 / 4 |
| First group | 85.931 / 86.020 | 37.662 / 34.932 | 52 / 48 | 6 / 6 |
| At least three groups | 85.824 / 85.939 | 36.168 / 34.172 | 50 / 47 | 6 / 6 |
| All four groups | 85.880 / 85.866 | 35.628 / 31.953 | 49 / 43 | 3 / 4 |

Compared with the material detector, the unanimous decision changed only damaged photos 021, 029, 044, 058, 059 and 062 for seed 42. For seed 7 it changed 011 instead of 062. Compared with the earlier shape pipeline, damaged photos 001 and 002 lost overlap in both runs. Photos 010, 030 and 037 also lost overlap in the second run.

The 15 largest masks still dominate. Removing them while keeping healthy alarms gives pooled structural Dice of 31.96 / 28.12%. Even removing a single damaged photo can lower the score to 84.97 / 84.94%. The [same resampling check](SITE_MATERIAL_FLOW.md#why-the-85-result-is-fragile) exceeded 85% in 60.87 / 60.23% of draws. These are development results on familiar photos.

## Verification

The standalone material command retrained the neural models for both seeds and reproduced the table in the [material report](SITE_MATERIAL_FLOW.md). We then rebuilt the four reference groups directly from the original photos and replayed the added step against the earlier per-photo counts. Its unanimous patch scores matched the prototype exactly. Predicted, annotated and correctly localized pixel counts matched on every breakfast-box photo for both seeds. The other four training collections failed the layout checks and retained their earlier counts. We did not retrain all five products in a single run.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --material-memory .artifacts/cross/breakfast_box
```

The columns are the earlier material detector, one reference group, a majority and unanimity. For the other collections the previous prediction passes through unchanged when the [layout checks](SITE_MATERIAL_FLOW.md) fail.
