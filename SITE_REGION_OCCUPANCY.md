# How much space does a normal item fill?

A small extra object in breakfast box 007 triggered a warning across 91,072 pixels in the first shared inventory run. The annotation covers 7,880 pixels. The model found the affected compartment but had no reliable outline for the extra object.

## Experiment

We revisited the [occupancy experiment](SITE_OCCUPANCY.md) inside the [shared regional inventory](SITE_REGION_INVENTORY.md). The new network receives only the horizontal and vertical offsets from the nearest detected center, divided by the estimated radius. It receives no absolute image coordinates or product name. Its training target is whether the pixel is colorful, using an Otsu threshold learned in and around the discovered region on 351 healthy photos.

The network can learn that coverage varies with direction. We compare it with a circular boundary at the measured radius. Both variants first run the [existing extension check](SITE_MATERIAL_RANGE.md) to handle an oversized item occupying normally empty space. The extension check alone narrowed photo 024 in both runs.

We reconsider only exact whole-region warnings. We require enough visible centers to explain the expected inventory. If there are extra centers we retain the expected number closest to the healthy appearance bank. The learned check finds connected patches of colorful pixels whose predicted occupancy is below 20%. The patch must be larger than any seen on 62 healthy validation photos. The probability threshold, grid spacing, order of checks and selection rules are manual choices.

## Paired replay on all 275 breakfast boxes

| Seed | Method | Logical Dice | Structural Dice | Mean structural Dice per damaged photo | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Incoming | 86.994% | 75.441% | 28.496% | 84.087% |
| 42 | Extension only | 86.994% | 76.986% | 28.998% | 84.515% |
| 42 | Extension and radius | 86.769% | 80.027% | 29.409% | 85.139% |
| 42 | Extension and learned occupancy | 86.994% | 81.206% | 30.128% | 85.622% |
| 7 | Incoming | 83.958% | 68.964% | 25.390% | 80.240% |
| 7 | Extension only | 83.958% | 70.431% | 25.892% | 80.658% |
| 7 | Extension and radius | 83.702% | 73.334% | 26.314% | 81.236% |
| 7 | Extension and learned occupancy | 83.958% | 76.602% | 27.571% | 82.283% |

A fresh end-to-end refit reproduced the learned scores at both seeds. Both methods refit on healthy photos and reproduced their prototype masks pixel for pixel. The circle also shrank logical photo 054 incorrectly. The learned model preserved all logical predictions. On 007 it marked 7,584 pixels in the first run, with 4,748 correct. The smaller mask reduced excess area at the cost of some missed pixels.

No method produced an alarm on the 102 healthy photos. None reduced the 52 and 54 complete misses out of 90 damaged boxes. This is a retrospective improvement in outlining existing detections. Fifteen large structural annotations account for 82.3% of all structural pixels, so pooled results alone can be misleading.

## Reproduction

```sh
python -m normal_parts.site_inventory_check /path/to/breakfast_box --local --partial --unseen --occupancy learned
python -m unittest tests.test_site_region_occupancy tests.test_site_region_inventory tests.test_site_region_exchange tests.test_site_material_range tests.test_site_occupancy tests.test_site_crowd
```

Replace `learned` with `radius` for the circular comparison or omit the occupancy option for the baseline.
