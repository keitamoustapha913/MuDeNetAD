# Where should a missing attachment have been?

The [end surface experiment](SITE_END_SURFACE.md) could identify rough material on a visible part. When an entire attachment is gone, there is no surface left to examine. We tested whether the remaining body can tell us where to look.

## Learning from intact parts

The existing mobile inventory found two recurring lengths, 115 and 171 pixels. We extracted 108 pairs of oriented end views from every third healthy training photo. The [direction model](SITE_DIRECTION.md) estimated a 26-pixel attachment from the width of the bright region. It ranked the attachment side above the free side on 53 and 54 of 58 healthy validation pairs, using automatically assigned directions as reference.

We simulated a body missing its attachment by pairing **two free ends** sampled from these normal views. We trained four small classifiers per seed on 600 synthetic pairs each, against intact pairs and candidate segments from healthy training photos. Each classifier receives three measurements.

* Strength of the recurring surface pattern at the weaker of the two ends. We learn the frequency from the median spectrum of free tips.
* Excess brightness around the brighter end, relative to the upper quartile of brightness at intact attachments.
* Excess brightness just outside either end, relative to the 95th percentile outside healthy free tips.

We look for shortened outlines supported by at least three detections at different or repeated brightness levels. Matching tolerates reversed direction. We average the four classifier scores and require a score above every candidate in healthy training and validation. An exploratory single network was sensitive to initialization. At inspection we reconsider only local nonempty warnings whose pixel area still matches the prediction before the patch palette stage. Equal area is an approximation and cannot prove that two masks are identical.

We compare marking both ends, choosing by mean brightness and choosing with the learned direction score. The final outline extends outward along the observed axis for the estimated attachment length.

## Screw-bag comparison

Pairs show seeds 42 and 7. Mean structural Dice gives each of the 82 damaged bags equal weight.

| Decision | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses |
|---|---:|---:|---:|
| Incoming | 75.015 / 74.020 | 64.252 / 64.598 | 10 / 9 |
| Mark both ends | 76.062 / 74.469 | 65.774 / 65.462 | 8 / 8 |
| Mean brightness | 76.916 / 75.311 | 66.719 / 66.407 | 8 / 8 |
| Learned direction | 76.916 / 75.311 | 66.719 / 66.407 | 8 / 8 |

Only damaged bags 024, 030 and 037 changed. Predicted regions covered 1,077 of 1,448 annotated pixels, 1,090 of 1,459 and 1,050 of 1,376 respectively. Both direction methods picked the same side on all three. This comparison supports selecting a single end but cannot establish that the ranker is better than average brightness. No healthy or logical predictions changed.

## Verification and limitations

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --free-ends
python -m unittest discover -s tests -p test_site_free_ends.py
```

We reused upstream inventories and predictions and fitted the new stage on healthy photos. A separate calculation with cached candidate views, separately fitted classifiers and projected corners reproduced all 341 final bag records at both seeds. All four alternatives passed class, annotation area and overlap bounds checks across 1,568 photographs per seed. Only screw bags qualified for the paired mobile inventory.

The segment search, three measurements, ensemble size, area test and rectangular projection are engineered. We inspected benchmark errors during development. Three improved photos are insufficient to establish generalization. A fresh end-to-end retraining and blind evaluation remain outstanding.
