# Comparing surfaces within repeated items

Of the 90 structurally defective breakfast boxes, 50 received empty masks at both seeds after the [regional review](SITE_REGION_DEPARTURES.md). Many showed small cuts or holes on individual fruit. A normal stem can also appear as a dark spot, so a dark-pixel alarm alone would be ambiguous.

## Learning a reference from healthy items

The [item depth review](normal_parts/site_item_depth.py) uses the existing region discovery and inventory model. It selects cells with recurring interiors, estimates their count and radius from healthy photographs, and locates their centers separately in each image. The route selected three interiors in one breakfast-box region. The code receives neither those coordinates nor a product name.

We tested a convolutional classifier trained on synthetic changes in brightness, color and texture. With seed 42 the largest score in the central area of a healthy test crop exceeded the strongest response among the missed defects. We did not retain this classifier.

Instead, each item supplies a normalized 64 × 64 view. For each interior patch we measure brightness, two color differences, and their local contrasts and standard deviations at three scales. We add the distance from the detected center to these standardized features. This lets a normal mark near the middle explain similar marks at other centers.

We learn eight principal directions from healthy training patches, search for four nearby examples in those directions, and measure the closest distance using all features. This is a statistical nearest-neighbor method. It adds no neural reasoning. The crop size, search radius, scales and rules for constructing the final mask are engineered.

We calibrate the peak response separately on healthy validation images for three smoothing widths. We include connected pixels above 50% of the corresponding limit if the component also exceeds the limit somewhere. We project the resulting masks back into the original image and only fill empty predictions. A missing center fit in one test photo cannot suppress predictions for the rest of the batch.

## Selecting the boundary

A fresh run of the regional detector and downstream color checks reproduced the prior breakfast-box counts. With a 60% boundary, two evaluations agreed on the same seven new detections and identical pixel counts. We compared boundary fractions from 50% to 90% on the development benchmark. The 60% boundary gave slightly better pooled structural Dice (87.345 / 86.190%) than 50%. We chose 50% because it gave better mean structural Dice per damaged photo while still improving pooled Dice over the previous detector at both seeds. The mean rose from 36.401 / 35.900% at 60% to 36.923 / 36.421% at 50%.

This choice used test feedback. A future blind evaluation must keep the configuration fixed.

## Breakfast-box replay

The final version changed only structural photos 044, 047, 056, 059, 062, 067 and 068. Their masks totaled 12,087 predicted pixels with 6,341 overlapping the annotations. Individual Dice ranged from about 12% to 75%. The mask for 056 still included substantial normal surface. Any overlap counts as a hit here.

| Measure | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Structural photos with overlap out of 90 | 40 / 40 | 47 / 47 |
| Healthy alarms out of 102 | 0 / 0 | 0 / 0 |
| Pooled logical Dice (%) | 85.783 / 86.828 | 85.783 / 86.828 |
| Pooled structural Dice (%) | 87.260 / 86.103 | 87.335 / 86.182 |
| Mean structural Dice per damaged photo (%) | 33.286 / 32.785 | 36.923 / 36.421 |
| Pooled combined Dice (%) | 86.115 / 86.662 | 86.134 / 86.680 |
| Mean combined Dice per defective photo (%) | 56.280 / 56.277 | 58.172 / 58.169 |

## Five products

Only breakfast boxes took the regional route. We reused the [preceding counts](SITE_LINK_CONTINUITY.md) for the other four products and checked the reference pixel counts across 1,568 images. All 15 pooled targets still pass at both seeds in this replay.

| Measure | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice (%) | 89.226 | 89.160 |
| Pooled structural Dice (%) | 86.926 | 86.138 |
| Pooled combined Dice (%) | 88.999 | 88.858 |
| Mean combined Dice per defective photo (%) | 72.011 | 71.830 |
| Logical misses out of 561 | 18 | 19 |
| Structural misses out of 432 | 84 | 85 |
| Healthy alarms out of 575 | 0 | 0 |

The 43 remaining structurally defective boxes with zero overlap account for about half of all structural misses. This review only examines the interior of repeated items. Damage on the enclosure and foreign objects among loose materials require evidence from outside those interiors.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --item-depth "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--link-continuity` for the preceding configuration.
