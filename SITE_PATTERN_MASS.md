# Can the detector recognize a shortage when parts move?

[Regional repair](SITE_SWAP_REPAIR.md) found no overlap on any of the 137 logical bag cases. A missing object has no visible pixels. Replacing a small area with its average appearance may change little when a part can be anywhere. We therefore tried a separate measurement of the entire photo. The main finding is that this helps flag unusual images. The evidence for accurate outlines is much weaker.

## Learning a quantity that usually stays constant

The [pattern model](normal_parts/site_pattern_mass.py) resizes a grayscale photo to 128 by 128. Each location contributes brightness and the mean and standard deviation of brightness in windows of width 3, 5, 9 and 15. Clustering sampled locations from healthy training photos gives 128 texture patterns. The model counts each pattern in 16 blocks.

A small network maps each pattern descriptor to four weights. For each output we want substantial variation across blocks and a stable sum across healthy photos. The objective minimizes the logarithm of the ratio of whole-photo variance to the sum of block variances. It also discourages correlated outputs. This objective does not establish that the outputs count physical objects.

We compared a linear [conservation model](CONSERVED.md) with regularization, a network with nonnegative weights summing to one over the vocabulary, and a network with signed weights. Signed weights can subtract a pattern that commonly varies with another. Each collection trains its own weights from healthy photos with the same algorithm. This differs from the repair model, which learns mixing weights on four other products.

For each photo we standardize the four totals with healthy training statistics and sum their squares. A score above the healthy validation maximum can fill an empty repair prediction. We threshold the spatial variation of the four normalized responses in healthy training photos and fill the convex hull. Every new alarm for a given fit receives the same outline.

## When should we allow a broad outline?

For each of four linear projections, we measure the fraction of total variance that remains when comparing photos at fixed locations. We require more than half for every projection. This manually chosen rule admitted bags, connectors and breakfast boxes at both seeds. It excluded bottles and pushpins. Seed 7 boxes barely passed at 0.505. Lighting and camera shifts can also produce high scores. This is a development heuristic, not evidence that the network has isolated object motion.

## Paired development results

Pairs show seeds 42 and 7. A hit means any positive overlap. Mean Dice includes zeros on missed logical photos. Pooled Dice includes false positives on healthy photos.

| Added measurement | Mobility check | Pooled Dice | Mean Dice | Hits of 561 | Healthy alarms of 575 |
|---|---|---:|---:|---:|---:|
| None | — | 35.44 / 35.38% | 20.14 / 20.05% | 212 / 212 | 17 / 17 |
| Linear | Off | 34.54 / 33.61% | 23.29 / 23.12% | 276 / 271 | 25 / 34 |
| Linear | On | 38.81 / 36.21% | 22.87 / 22.70% | 254 / 257 | 20 / 27 |
| Nonnegative | Off | 36.15 / 36.21% | 23.94 / 22.57% | 275 / 254 | 35 / 35 |
| Nonnegative | On | 39.89 / 39.51% | 22.47 / 22.34% | 244 / 243 | 17 / 22 |
| Signed | Off | 38.10 / 40.17% | 23.89 / 23.60% | 279 / 266 | 24 / 21 |
| Signed | On | 40.37 / 41.23% | 23.30 / 23.09% | 260 / 253 | 18 / 19 |
| Signed, whole-photo control | On | 41.14 / 42.44% | 23.19 / 23.12% | 260 / 253 | 18 / 19 |

## Do the new outlines identify the right pixels?

| Product | Repair pooled Dice | Signed with mobility check | Additional hits | Additional cases above 50% Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 52.64 / 52.63% | 52.64 / 52.63% | 0 / 0 | 0 / 0 |
| Breakfast box | 56.98 / 57.17% | 56.98 / 57.39% | 0 / 1 | 0 / 0 |
| Screw bag | 0 / 0% | 11.82 / 17.17% | 9 / 15 | 4 / 7 |
| Splicing connectors | 3.52 / 3.48% | 34.01 / 34.08% | 39 / 25 | 15 / 12 |
| Pushpins | 54.34 / 54.37% | 54.34 / 54.37% | 0 / 0 | 0 / 0 |

The new bag masks covered 66.02% and 62.50% of the grid. Only 30.57% and 29.86% of their predicted pixels were correct. Connector masks covered 39.45% and 42.19% with precision of 39.09% and 48.93%.

Marking the whole photo on the same additional alarms beat the proposed outlines on pooled Dice at both seeds. Mean Dice differed by less than 0.12 percentage points. The detection gains do not demonstrate precise component localization. The stronger hybrid predictions remain unchanged.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the same order.

```bash
python -m normal_parts.site_pattern_mass_check "${roots[@]}"
python -m unittest discover -s tests -p test_site_pattern_mass.py
```

The [check](normal_parts/site_pattern_mass_check.py) reports the four mobility fractions and arrays of pooled Dice, mean Dice, hits and healthy alarms in table order. Additional mask statistics exclude all photos already marked by repair.

## Verification and a photo-specific localization test

A separate run from the source photos reproduced all twelve printed product and aggregate rows for the first seven methods to the reported precision. The whole-photo control and additional mask statistics were evaluated separately on the cached predictions. This comparison checks aggregate results, not pixel identity.

A stronger test asks whether the network can locate the source of a count error in each individual photo. The [location experiment](normal_parts/site_pattern_location.py) keeps the signed network and removes both the broad support and the regional repair model. We average the four responses within each grid cell, subtract the healthy mean at that location and divide by the standard deviation of each corresponding photo total. A cell's contribution is the dot product of its standardized deviation with the sum of those deviations over the photo. The contributions sum to the squared standardized total error. Negative contributions counteract that error. We use the [two-window agreement rule](SITE_SWAP_CALIBRATION.md) with healthy validation thresholds.

We compared two controls that keep the same set of alarms. One rotates each predicted grid by 180 degrees, recomputing pixel area after rotation. The other exchanges masks only among alarmed photos within the same product. It averages all nonzero cyclic shifts, so each photo gets each other mask exactly once. Identical pixel areas for corresponding cells within a product make the pooled denominator invariant to exchange. Empty predictions stay empty.

| Product | Actual pooled Dice | Rotated | Exchanged |
|---|---:|---:|---:|
| Juice bottle | 32.02 / 31.66% | 21.99 / 21.38% | 19.72 / 20.71% |
| Breakfast box | 42.94 / 42.57% | 11.93 / 18.49% | 20.97 / 23.10% |
| Screw bag | 0.17 / 1.20% | 0.06 / 0.74% | 0.12 / 0.95% |
| Splicing connectors | 25.04 / 23.17% | 24.14 / 22.56% | 19.59 / 21.35% |
| Pushpins | 49.58 / 46.82% | 45.05 / 45.95% | 21.22 / 24.38% |
| **All five** | **29.25 / 29.17%** | **18.82 / 19.95%** | **16.00 / 17.91%** |

The local method raised alarms on 195 and 185 photos, including 5 and 2 healthy ones. It touched 178 and 170 of 561 logical cases. Its advantage over exchanging masks suggests that some information is specific to the individual photo. Mask size also travels with the exchanged mask, so that comparison alone cannot isolate position. On connectors, rotating the mask loses less than one percentage point. On bags the method rarely raises an alarm at all. Testing separate object identities and quantities remains a priority.

Run `python -m normal_parts.site_pattern_location "${roots[@]}"` for alarm counts and the three Dice columns. The benchmark has been inspected during development and these comparisons do not establish blind transfer.
