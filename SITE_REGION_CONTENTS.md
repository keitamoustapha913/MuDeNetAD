# Finding a missing item when its compartment is still visible

The [patch recovery classifier](SITE_PATCH_RECOVERY.md) with extended agreement did not recover any missed pushpin defects. In the first run, 33 logical pushpin cases still had empty predictions. In several large misses the detector found all 15 compartments. A compartment could be empty even when its boundary looked normal.

## Reusing the discovered layout

We use the same partition that the regional prediction network uses, without supplying product names, counts or locations. For every collection we apply the earlier [conservation objective](SITE_CELL_CONSERVATION.md) directly on this partition at 128 by 128 resolution. It rewards a foreground color response that moves within regions while its total inside each region stays consistent across healthy images.

The [new comparison](normal_parts/site_region_contents.py) tests three options. The first selects a single channel threshold on every sixth healthy training photo. The second trains a neural network on that sample. The third trains the same network on all healthy training photos. Each estimates typical foreground mass per region from all healthy training photos. We decline the entire check if any region has typical mass below one pixel or a normal training or validation example outside half to one and a half times its median. These limits are engineered. A shortage marks the region and a surplus marks the visible foreground. This measures a quantity associated with objects and does not establish exact object counting.

Sampling was unreliable. At seed 42 the sampled model assigned a healthy pushpin compartment 2.126 times the typical mass. It therefore declined the collection. With all training images the healthy ratios ranged from 0.551 to 1.342 at seed 42 and 0.533 to 1.354 at seed 7.

## Does the choice of evidence matter?

Pairs show seeds 42 and 7. Fill uses contents only on empty predictions. First uses the contents warning when present, preserving the previous result otherwise. Pooled scores include healthy alarms.

| Policy | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Hits / 993 | Mean combined Dice (%) |
|---|---:|---:|---:|---:|---:|
| Previous patch recovery | 66.302 / 64.745 | 33.958 / 34.141 | 63.337 / 61.572 | 504 / 498 | 29.431 / 28.647 |
| Threshold fill | 67.883 / 66.159 | 33.879 / 34.062 | 64.777 / 62.851 | 539 / 531 | 32.194 / 31.260 |
| Sampled network fill | 66.302 / 66.161 | 33.958 / 34.067 | 63.337 / 62.854 | 504 / 531 | 29.431 / 31.275 |
| Full network fill | 67.883 / 66.161 | 33.883 / 34.067 | 64.778 / 62.854 | 539 / 531 | 32.196 / 31.275 |
| Threshold first | 70.243 / 68.577 | 34.080 / 34.426 | 66.998 / 65.145 | 550 / 542 | 34.287 / 33.426 |
| Sampled network first | 66.356 / 68.774 | 33.969 / 34.267 | 63.329 / 65.214 | 504 / 543 | 29.398 / 33.434 |
| Full network first | 70.295 / 68.774 | 33.997 / 34.267 | 66.956 / 65.214 | 551 / 543 | 34.228 / 33.434 |

All rows flagged 55 / 49 healthy photos. The threshold control was competitive with the full network. Measuring contents supplied most of the benefit. The full network recovered 42 / 40 logical and five structural cases without losing a previous overlap. All new hits came from pushpins.

| Pushpin measure | Previous | Full network first |
|---|---:|---:|
| Logical Dice (%) | 34.011 / 37.714 | 81.694 / 82.097 |
| Mean logical Dice per photo (%) | 17.781 / 18.986 | 66.729 / 67.541 |
| Logical overlaps / 91 | 39 / 41 | 81 / 81 |
| Structural Dice (%) | 2.604 / 2.566 | 3.416 / 3.424 |
| Healthy alarms / 138 | 30 / 32 | 30 / 32 |

The full network also changed 12 breakfast box predictions in each run. Mean combined Dice there fell from 28.159 / 27.565% to 27.968 / 27.434%. Bottles, bags and connectors retained the previous predictions. The five-product detector remains below target. Structural localization and false alarms on healthy trays are major weaknesses.

## Reproduction

We refitted the contents models on cached healthy grids and layouts and combined their counts with the earlier patch recovery evaluation. Predicted, annotated and correctly localized pixel counts matched the prototype for all seven policies across all 1,568 photographs at both seeds. Results are retrospective. To run from the image directories use

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --occupancy ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```

The [component vote experiment](SITE_PART_VOTE.md) checks whether an aligned part agrees with the surrounding product appearance.
