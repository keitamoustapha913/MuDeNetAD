# Does an unusual color cover an entire object?

The [inventory review](SITE_CONTOUR_INVENTORY.md) left two opposite errors. In damaged bag 050 the warning filled much of the space inside a faint green outline. In 057 the detector found a bright yellow region but missed much of the surrounding object. Simply using a color threshold for every candidate lowered both pooled and mean structural Dice.

## Comparing color and texture

The [optional review](normal_parts/site_color_support.py) uses the existing foreground network trained from approximate component masks in healthy images. It evaluates texture before removing known components. A local warning within the normal template area budget must have an unusual color at both patch sizes. Only screw bags have the required fitted inventory in this replay.

* If the color region contains no high-confidence foreground, use the smaller fine-scale outline when most of that outline overlaps the original two-scale color region.
* Otherwise, find the connected foreground region with the most overlap. Expand only if it is larger than the color region and more than half of that foreground region lies within the color region. This rejects long chains of touching components.
* Compare the union with its convex hull, the region inside a tight elastic band around both outlines. Keep the prior alarm if the union would not increase its area.

An earlier rule required coverage of most of the color region alone. It expanded 044 into adjacent material for seed 42, lowering mean structural Dice to 69.608%. We revised the rule after observing this failure. The texture classifier is learned. The selection criteria and convex completion are engineered, and the reported improvement depends on two development images.

## Screw-bag results

Pairs show seeds 42 and 7. Mean Dice includes all 82 damaged bags.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) |
|---|---:|---:|
| Incoming | 80.188 / 79.847 | 69.661 / 69.388 |
| Always take the two-scale color mask when available | 80.134 / 79.805 | 68.720 / 68.892 |
| Narrow smooth marks only | 80.533 / 80.102 | 69.862 / 69.546 |
| Also expand isolated objects | 80.939 / 80.436 | 70.004 / 69.664 |
| Also complete the outer boundary | 81.063 / 80.590 | 70.038 / 69.708 |

Dice on 050 rose from 61.68% and 65.20% to 78.17% in both runs. The narrower outline lost some true pixels but eliminated more false positives. On 057 Dice rose from 75.55% to 89.98% and 88.81%. No other final rows changed. Six damaged bags still had zero overlap in each run.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --color-support
```

The comparison reused fitted upstream models and prior predictions. We checked class membership and annotated pixel counts against independent references for all five methods on 1,568 photos per seed. The two seeds share the same photos. A blind evaluation remains necessary.
