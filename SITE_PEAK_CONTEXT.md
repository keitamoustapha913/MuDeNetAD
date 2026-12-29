# When do two networks agree on a weak warning?

The [centered item detector](SITE_ITEM_INJURY.md) found the location of some cuts but gave them low scores. Healthy stems and folds could receive higher scores. A second classifier trained on artificial marks around these peaks still flagged healthy patches. We tried a different training task to obtain another estimate of damage location.

## Two views of the same item

The [new network](normal_parts/site_peak_context.py) uses the existing landmark crops and the same convolutional architecture. It trains for 400 batches on narrow irregular paths that reduce brightness while retaining surface texture. The earlier network learned from a mixture of bright and dark marks with an opposing rim. Both use only normal training photos and generated masks.

The shadow network selects its strongest three-by-three average across all detected items. We read the earlier network's score at that same location. The weaker of the two scores must exceed the highest such value on healthy validation images. In the final check both networks must also have chosen exactly the same item and grid cell independently. Each cell represents about 2.7 pixels per side on these boxes.

For each network we mark cells in the selected item with a raw score above its local three-by-three average at the selected point. We combine the two masks, expand by one cell and map back to the photo. The outline can include multiple disconnected areas. We fill only empty predictions.

## Breakfast boxes

Pairs show seeds 42 and 7. Mean structural Dice gives equal weight to all 90 damaged boxes.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses | Alarms on 102 healthy boxes |
|---|---:|---:|---:|---:|
| Incoming | 86.207 / 85.248 | 45.612 / 44.745 | 28 / 29 | 0 / 0 |
| First network above healthy median, new single-map outline | 85.996 / 84.949 | 46.400 / 45.627 | 24 / 24 | 36 / 50 |
| Joint score | 86.199 / 85.214 | 46.368 / 44.979 | 26 / 28 | 1 / 3 |
| Also require matching peaks | 86.221 / 85.252 | 46.368 / 44.979 | 26 / 28 | 0 / 0 |

Agreement removed the new healthy alarms without losing the joint score's recoveries. On 052 the final masks overlapped 220 and 148 of 1,169 annotated pixels. On 056 the first run covered 341 of 1,259 pixels. The two peaks were one grid cell apart in the second run. Cases 057 and 058 still have no overlap. The result is sensitive to small changes in peak location, and the second run's gain depends entirely on 052.

## Lowering the earlier threshold alone

As a separate diagnostic we kept the earlier texture gate and outline rule and replaced its maximum healthy score with a percentile of the 62 validation peaks. These controls are separate from the median comparison above, which changes the outline and omits the texture check.

| Validation percentile | Pooled structural Dice (%) | Complete misses | Healthy alarms |
|---|---:|---:|---:|
| 95 | 86.042 / 85.021 | 28 / 26 | 6 / 7 |
| 90 | 85.904 / 84.867 | 27 / 26 | 8 / 12 |
| 75 | 85.760 / 84.432 | 26 / 24 | 13 / 25 |
| 50 | 84.505 / 83.163 | 24 / 24 | 28 / 40 |

Every tested reduction introduced false alarms. Several recovered more cases than the agreement rule but also reduced pooled overlap.

## Verification and limitations

Repeating shadow training and evaluation from disk with the same upstream networks reproduced every per-photo count for the four main methods at both seeds. Only breakfast boxes supplied an eligible assortment model. Other products kept their predictions. We checked class order, annotated areas and overlap bounds for all four methods on 1,568 photographs per seed. The two seeds share the same development benchmark. We inspected failures while comparing classifiers, crop scales, score combinations, peak distance and outline sizes. This experiment provides no blind estimate of transfer to unfamiliar items.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --peak-context
python -m unittest discover -s tests -p test_site_peak_context.py
```
