# How much of a material region should be marked?

The [shared inventory detector](SITE_INVENTORY_CHECK.md) marked the right compartment on many damaged breakfast boxes but gave it the wrong outline. One prediction covered 91,072 pixels for a 499-pixel defect. A different group had mixing across two compartments, and marking just the patches classified as unexpected left large gaps.

## Recognizing mixed regions

For every ordered pair of regions with different learned material codes, summarize the neural classifier's output with four numbers. Each region supplies the average probability of its usual material and the average probability of the partner's material. The inputs have no image coordinates or product names.

The exchange network sees artificial mixtures of these summaries from every sixth healthy training photo. Each side independently has a 60% chance of receiving a random fraction of its partner's distribution. We also sometimes remove evidence from either side. The positive examples require exchange in both directions, a sum of fractions above 0.45, neither fraction reaching 0.92 and neither side losing evidence. The other cases teach the network to distinguish one-way replacement, near-total substitution and absence. A positive logit in either direction marks both regions. This replaces the earlier mask and can discard an unrelated warning.

## Looking for a local exception

For each discovered region, store six measurements per patch from every fifth healthy training photo. These describe color and texture at the smaller of the two patch scales. Whiten the measurements using their covariance and index them in a nearest-neighbor tree. For each query patch find its distance from the closest healthy patch in the same region. Calibrate the largest distance on healthy validation images.

* To refine a broad warning, require at least 80% of the region to be marked and total predicted area no larger than 110% of its area. Require peak distance above 1.15 times the validation maximum.
* For an empty prediction require a peak above 1.5 times that maximum.
* Outline patches above both 33% of the validation maximum and 15% of the current peak. Decline the correction if more than a quarter of the region qualifies. Preserve earlier warnings outside the region.

The patch comparison is statistical. The region discovery and exchange prediction use neural networks. The synthetic training rules, cutoffs and choice of experiments reflect inspection of this benchmark. Independent validation remains open.

## Reproduction

```bash
python -m normal_parts.site_inventory_check "$BREAKFAST"
python -m normal_parts.site_inventory_check "$BREAKFAST" --exchange
python -m normal_parts.site_inventory_check "$BREAKFAST" --local
python -m unittest tests.test_site_region_exchange tests.test_site_region_inventory tests.test_site_motion_inventory
```

The local option includes the exchange check. Both are optional and only affect collections that learn a regional inventory.

## Results on 275 breakfast boxes

The two optional stages were independently refitted from healthy images with seeds 42 and 7. The seed 42 baseline comes from the full five-product run. The seed 7 baseline below is from the earlier in-memory mask audit.

| Seed | Method | Structural Dice | Mean per damaged photo | Structural misses | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Inventory | 46.32% | 17.19% | 56/90 | 76.43% |
| 42 | Exchange | 63.73% | 20.30% | 56/90 | 80.38% |
| 42 | Exchange and local patches | 75.40% | 27.95% | 53/90 | 84.08% |
| 7 | Inventory | 44.65% | 15.70% | 57/90 | 73.54% |
| 7 | Exchange | 59.40% | 18.24% | 57/90 | 77.13% |
| 7 | Exchange and local patches | 68.92% | 24.85% | 55/90 | 80.23% |

All stages retained 86.99 / 83.96% logical Dice with zero alarms on 102 healthy photos. The exchange step improved outlines on already detected defects. The local step recovered three and two more physical defects. Both starts now pass the combined target. Structural performance still falls short, particularly when each photo has equal weight.
