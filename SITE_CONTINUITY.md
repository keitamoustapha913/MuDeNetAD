# Checking whether a link still looks normal

Nine healthy connector photos triggered alarms in both runs. In the first run these accounted for 65,007 false pixels. Some marks covered an entire housing near the edge of a photo. Others followed a smoothly bending wire. The local appearance detector disagreed with the relationship and support checks.

## Rechecking the evidence

For products with a learned [visible link](SITE_VISIBLE_LINK.md), the new stage tests whether a broad warning is consistent with the normal link.

1. Find the two supports and measure the median color of the material spanning them. Require long connected regions with measurable material at both ends of the gap. Leave space near each support so its color cannot dominate.
2. In each interior column find the closest smoothed color to that median. Searching every row accommodates bending. Learn the upper limits of the maximum and 95th percentile of these distances from healthy validation photos. There were 58 measurable examples out of 60.
3. Preserve warnings if the link model detects an abnormal relationship, if the color distribution exceeds healthy limits at any of three scales, or if the measurements are unavailable. Skip small warnings below ten squared link widths and masks covering more than half the photo.
4. Only clear a warning if it was already present before the neural support check and remained identical. The unprotected experiment shows why this matters. On four damaged housings the link looked normal but the neural check found real damage.

Column matches alone cannot establish that the material is continuous. The span check and other safeguards reduce this risk. The rules, search scales and size limits were chosen manually during retrospective investigation. This is a hybrid check within the standalone experiment.

## Results on 312 connector photos

Numbers give training seeds 42 and 7. Pooled scores include healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 85 | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 69.14 / 68.11 | 35.26 / 35.34 | 42 / 41 | 9 / 9 |
| Clear even after a support correction | 77.35 / 75.18 | 33.04 / 33.10 | 46 / 45 | 1 / 1 |
| Protect support corrections | 77.49 / 75.13 | 35.26 / 35.34 | 42 / 41 | 1 / 1 |

The protected version clears eight healthy warnings and one misplaced warning on damaged photo 044. It still misses the damage in that photo. No true positive pixels were lost or gained. Logical Dice reached 93.72% and 93.65%, and combined Dice reached 92.92% and 92.70%. Logical predictions stayed unchanged. The change in logical Dice comes from including healthy false positives.

Refitting the bridge, visible support and continuity checks reproduced the incoming visible masks and both variants on all 312 photos at each seed, using cached predictions before the support check. With [previous counts](SITE_ROD.md) for the other four products, five-product structural Dice reached 82.28% and 81.69%. Healthy alarms fell from 29 and 28 to 21 and 20. Both runs still pass 12 of 15 pooled targets. A full retraining of the entire pipeline and an independent test remain outstanding.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --continuity
python -m unittest tests.test_site_continuity
```
