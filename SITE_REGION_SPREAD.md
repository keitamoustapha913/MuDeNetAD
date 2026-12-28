# How far does the other material spread?

The [local contrast check](SITE_REGION_CONTRAST.md) helped with small patches. A different failure remained on large mixtures. On structural photo 081 one run identified both affected regions. The other highlighted only 40,960 pixels for a 105,590-pixel annotation.

We reuse the material network's probability map. If the same material dominates two regions and an alarm already covers at least half the receiving region, we check the spatial extent of the transfer. After averaging over seven grid cells per side, the other material must score above 0.15 over at least 80% of the receiving region. We then fill that region. We also include the partner if its own average disagreement exceeds the maximum seen on healthy validation images. The coverage rules and cutoffs were selected with benchmark feedback.

## Paired replays on all 275 photos

| Seed | Method | Logical Dice | Structural Dice | Combined Dice |
|---|---|---:|---:|---:|
| 42 | Incoming | 86.994% | 86.211% | 86.818% |
| 42 | Majority alone | 87.030% | 86.924% | 87.006% |
| 42 | Require spread | 87.018% | 86.924% | 86.996% |
| 42 | Also check partner | 87.018% | 86.924% | 86.996% |
| 7 | Incoming | 83.958% | 79.722% | 83.027% |
| 7 | Majority alone | 83.981% | 84.704% | 84.145% |
| 7 | Require spread | 84.110% | 84.704% | 84.245% |
| 7 | Also check partner | 84.110% | 86.185% | 84.586% |

The partner check recovered more of photo 081 in the second run. It added 39,296 predicted pixels there. Requiring an additional exchange-network score above 0.2 in either direction left all final masks unchanged, so the implementation omits that condition. Using this score alone to add the partner also expanded photo 088 incorrectly.

Both final implementations matched the paired prototype pixel for pixel. Logical misses stayed at 2 and 5 out of 83. There were no false alarms on 102 healthy photos. The 15 largest structural annotations account for 82.3% of the labeled damage, so we split them out below.

| Structural subset | Pooled Dice, 42 / 7 | Mean per photo, 42 / 7 | No overlap, 42 / 7 |
|---|---:|---:|---:|
| Largest 15 | 93.423 / 93.073% | 92.172 / 92.023% | 0 / 0 |
| Other 75 | 50.080 / 47.979% | 20.364 / 18.644% | 52 / 54 |
| All 90 | 86.924 / 86.185% | 32.332 / 30.874% | 52 / 54 |

Both pooled scores clear 85% in these replays. Small defects remain a major weakness.

## Reproduction

```sh
python -m normal_parts.site_inventory_check /path/to/breakfast_box --local --partial --unseen --occupancy learned --contrast --spread
python -m unittest tests.test_site_region_contrast tests.test_site_region_occupancy tests.test_site_region_inventory tests.test_site_region_exchange
```
