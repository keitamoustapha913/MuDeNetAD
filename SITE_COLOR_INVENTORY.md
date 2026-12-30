# Can a familiar compartment contain the wrong mix?

Breakfast boxes accounted for about 2.96 million incorrectly marked or missed logical pixels at seed 42, more than any other product after the [texture review](SITE_SPECTRUM.md). Some compartments looked familiar to the [texture classifier](SITE_TEXTURE_REGIONS.md) even when one ingredient was absent. The detector could highlight large areas elsewhere. A second issue was that an earlier warning prevented the learned item mix from correcting the outline.

## What changes

The [color inventory experiment](normal_parts/site_color_inventory.py) requires both recurring texture regions and a concentration of repeated items learned from normal training examples. It preserves existing conservative texture alarms. For other photos it compares three sources of evidence.

1. For each region, the [color network](normal_parts/site_material_mixture.py) groups pixels by hue. We sample every fourth pixel from smoothed full-resolution images. The network rewards confident assignments and a diverse mix within each normal photo. A group must account for at least 2% of the region in every training and validation example. A drop below half the smallest healthy share marks the region. The control checks the tails of the hue distribution directly.
2. When the expected number of items is present but their learned type mixture is unusual, we give the area occupied by those items priority over other proposals.
3. Previously an extra item disabled that check. We now also review a type imbalance among the strongest expected items if the extra peak exceeds both the strongest healthy spare and the tenth percentile of the weakest expected peak. This last change affected two logical images at each seed.

None of these choices requires an ingredient name or a supplied compartment boundary. The decision rules and thresholds are engineered. We inspected test errors during development.

## Breakfast box results

Each pair gives seeds 42 and 7. Pooled Dice includes healthy alarms.

| Policy | Logical (%) | Structural (%) | Combined (%) |
|---|---:|---:|---:|
| Previous | 69.249 / 69.645 | 68.036 / 66.507 | 69.742 / 69.617 |
| Direct hue check | 78.902 / 79.638 | 68.187 / 66.649 | 77.325 / 77.399 |
| Learned hue groups | 78.895 / 79.633 | 68.187 / 66.649 | 77.322 / 77.398 |
| Learned groups and item priority | 81.372 / 82.172 | 67.917 / 66.649 | 79.193 / 79.389 |
| Also review excess items | **83.021 / 83.839** | 67.917 / 66.649 | **80.510 / 80.720** |

The simpler hue check essentially tied the neural classifier. These results support checking the mixture, with no demonstrated advantage from the neural representation itself. The item priority reduced structural Dice slightly at seed 42. Logical overlap rose from 73 / 72 to 81 / 80 of 83 boxes. Structural overlap stayed at 28 of 90. Healthy alarms stayed at 4 / 3 of 102. Mean combined Dice per defective box rose from 39.340 / 38.897% to 48.401 / 48.108%.

## Reproduction

The final column printed for each metric includes the surplus review. The previous column uses the learned groups and item priority alone.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --ingredients ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
