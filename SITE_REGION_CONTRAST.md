# A local defect can trigger a whole material warning

A dark spot in breakfast box 029 occupied 4,310 pixels. The first run marked all 63,744 pixels of its learned material region. A material classifier can still recognize much of the original food in this situation. We used that fact to decide when to reconsider the warning.

Following the [earlier range experiment](SITE_MATERIAL_RANGE.md), we compare each region's minimum with its own mean. The shared inventory variant measures brightness, saturation and brightness variation in three neighborhoods on a quarter-resolution grid. It learns the minimum ratio across healthy training and validation photos for each measurement inside the region.

Only a warning covering exactly one learned material region is eligible. We skip the region with individually counted items and require the neural classifier to give the expected material at least 50% average probability. The measurement furthest below its normal ratio selects a connected patch containing the minimum. We use the healthy 0.1st percentile as its boundary, reject patches larger than half the region and expand texture warnings by a quarter of the averaging width. These are engineered choices.

## Breakfast-box paired replays

| Seed | Boundary | Logical Dice | Structural Dice | Mean structural Dice per damaged photo | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | [Incoming](SITE_REGION_OCCUPANCY.md) | 86.994% | 81.206% | 30.128% | 85.622% |
| 42 | Local contrast | 86.994% | 86.211% | 32.083% | 86.818% |
| 7 | Incoming | 83.958% | 76.602% | 27.571% | 82.283% |
| 7 | Local contrast | 83.958% | 79.722% | 29.113% | 83.027% |

On 029 the first run marked 5,024 pixels and retained 3,851 correct pixels. We also tried the first and fifth percentiles. Structural Dice reached 86.136% and 85.893% for seed 42, and 79.669% and 79.439% for seed 7. We used benchmark feedback when selecting the boundary.

Both implementation replays reproduced the prototype masks on all 275 photos. Four structural masks changed at seed 42 and three at seed 7. Healthy alarms remained zero and 52 and 54 of 90 damaged photos still had no overlap. Seed 7 missed large portions of some mixed materials. The structural target is not reproducibly met at this stage.

Append `--contrast` to the [occupancy command](SITE_REGION_OCCUPANCY.md#reproduction). Run `python -m unittest tests.test_site_region_contrast tests.test_site_region_occupancy` for focused checks.
