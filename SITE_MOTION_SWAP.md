# Which moving parts tell us about the rest of the product?

The [stable cell experiment](SITE_STABLE_CELLS.md) still missed 62 of 142 logical bottle defects. Counting material in fixed compartments cannot explain why a normal fruit illustration conflicts with a normal liquid. We tested whether learning to recognize exchanges of moving parts could close this gap.

## What was reused and what changed?

The optional motion stage runs after mobile, paired, regional and stable cell discovery decline. Only bottles reached this stage on these five collections. The existing [motion detector](SITE_MOTION_FOREGROUND.md) learns groups of pixels moving together, registers each component independently and clusters product appearances. We retained its foreground, interior, variant and frame checks. No supplied label coordinates or product names enter the selection. The two fits found the two labels in opposite orders.

The new [compatibility network](normal_parts/site_motion_swap.py) compares a local template match vector with a scene appearance vector. All detected parts share the same small network. The model sees intact combinations and random combinations of components from different healthy views. Some random exchanges are compatible. We train on those noisy examples without fruit names or defect labels. A conflict must exceed both zero and the highest score on the intact training and validation examples for that part.

For comparison we keep the rest of the detector fixed, including the original context network's role in resolving ambiguous scene appearance and tracking relative motion. We disable just the joint conflict alarm, shuffle scene identities before training, retain the previous masked reconstruction decision, or use the new exchange classifier. The separate predictability check only accepts exchange alarms on components that passed the earlier out-of-sample feature prediction test against a shuffled baseline.

## What the exchange task taught us

Each of 54 validation views received one component code from each of the other 53 views. This is a diagnostic on calibration data. The 2,862 ordered pairs reuse photographs and are not independent test samples.

| Exchanged component | Same appearance group | Different appearance group |
|---|---:|---:|
| Upper label, seed 42 | 0 / 974 | 1,888 / 1,888 |
| Upper label, seed 7 | 0 / 974 | 1,888 / 1,888 |
| Lower label, seed 42 | 0 / 974 | 134 / 1,888 |
| Lower label, seed 7 | 0 / 974 | 0 / 1,888 |

The numbers count alarms. The upper label tracked the scene group. The lower label triggered unexpected conflicts at seed 42. On damaged bottle 081 the detector marked 38,342 pixels for a 1,332-pixel annotation. Only 1,041 marked pixels overlapped the damage. The earlier reconstruction check marked 932 pixels with 917 correct. We investigated the lower label after seeing this error, so the predictability comparison is retrospective.

## Bottle logical results

Pairs give seeds 42 and 7. Both reconstruction and exchange use the same motion and surface models.

| Joint conflict alarm | Pooled logical Dice | Mean per logical photo | Cases with overlap out of 142 |
|---|---:|---:|---:|
| Disabled | 72.00 / 69.52% | 74.29 / 72.19% | 133 / 131 |
| Shuffled scene training | 80.51 / 69.52% | 81.07 / 72.19% | 137 / 131 |
| Masked reconstruction | 86.76 / 86.89% | 86.77 / 85.55% | 141 / 141 |
| Exchange classifier | 86.76 / 86.89% | 86.77 / 85.55% | 141 / 141 |

The exchange classifier matched reconstruction on logical cases. Its extra false alarm on a damaged photo lowered bottle structural Dice from 85.84% to 82.70% at seed 42. Most of the gain over the previous pattern fallback came from routing to the existing motion detector. The experiment does not show that the new network surpasses reconstruction.

Restricting exchange warnings to predictable components recovered the earlier structural result. At both seeds it matched reconstruction on every bottle's predicted area and overlap. The original four comparisons reproduced every count record on a second pass using the same fitted motion models and freshly trained exchange classifiers.

## All five products, including physical damage

The earlier five-product experiments reported logical scores. We now also evaluate the exact same masks on physically damaged products. The new audit includes all 1,568 photographs in each run, including 81 damaged pushpin trays that were outside the previous cell comparison. It counts healthy false alarms once per metric, checks the class and annotated pixel count of every record against freshly loaded annotations, and rejects intersections larger than either mask.

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottles | 86.76 / 86.89% | 85.84 / 86.09% | 86.65 / 86.82% |
| Breakfast boxes | 86.11 / 82.41% | 44.36 / 38.73% | 74.74 / 70.64% |
| Screw bags | 80.30 / 85.07% | 1.44 / 2.53% | 73.23 / 76.05% |
| Splicing connectors | 95.39 / 95.33% | 19.94 / 20.35% | 90.96 / 91.01% |
| Pushpins | 91.82 / 91.82% | 28.38 / 23.26% | 91.06 / 90.38% |

| Five-product metric with predictability check | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 87.001% | 87.616% |
| Pooled structural Dice | 39.755% | 35.030% |
| Pooled combined Dice | 80.824% | 80.360% |
| Mean logical Dice per defective photo | 78.480% | 78.516% |
| Mean structural Dice per defective photo | 22.077% | 22.493% |
| Mean combined Dice per defective photo | 53.942% | 54.144% |
| Logical cases with overlap | 535 / 561 | 535 / 561 |
| Damaged products with overlap | 171 / 432 | 178 / 432 |
| Healthy alarms | 14 / 575 | 19 / 575 |

We fitted both bottle models from the original photos and reran the expanded pushpin evaluation. For the other three products we used the existing in-memory count records. All groups passed the independent annotation recount. This checks denominators and overlap bounds. It cannot verify the original pixel locations from counts alone.

The ten largest false-positive areas on bags account for 97.9% and 89.5% of all excess pixels in the structural comparisons, including healthy photos. The corresponding figures for boxes are 68.7% and 55.6%. Investigating why local damage triggers enclosure-wide alarms on bags is a high priority. Suppressing broad alarms alone cannot recover the 67 and 64 completely missed damaged bags.

These experimental detectors use learned components and engineered routing, thresholds and outlines. They have limited physical damage detection outside bottles. Large logical annotations dominate the pooled combined score. The stronger [audited hybrid system](FIVE_PRODUCT_PROGRESS.md#latest-audited-shared-inventory-results) remains a separate benchmark.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_motion_swap_check "${roots[0]}"
python -m normal_parts.site_set_route "${roots[@]}" --motion
python -m unittest discover -s tests -p 'test_site_motion_swap.py'
```

The five-product command reports pooled Dice, mean Dice, cases with overlap and healthy alarms in method order. The per-product report includes excess and missed pixel counts for the predictability check.
