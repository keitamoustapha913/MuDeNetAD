# Which component predicts the appearance of the rest of the product?

The [patch location pipeline](SITE_PATCH_LOCATION.md) used conserved foreground for bottles. That measure could change with the liquid color even when nothing was wrong. Its logical Dice was 22.59% and 19.84%. The largest remaining source of pixel error was the bottle collection.

## Finding components shared by all variants

The [new branch](normal_parts/site_variant_templates.py) clusters whole-image color histograms using the existing silhouette-based selection of the number of appearance groups. For each group it finds pixels covered by the earlier region proposals in more than half of healthy training images. Intersecting these masks across groups removes areas specific to one appearance. We require the number of remaining regions to agree with the previously discovered count.

On 335 healthy bottles this gave groups of 112, 111 and 112 and two common regions. The procedure did not receive fruit names or coordinates. It uses [registration](normal_parts/data.py) and [template matching](normal_parts/atlas.py) to follow each component independently. Its templates supply one match score per appearance group. The scene vote uses pixels that vary across the groups outside the usual movement envelopes.

## Checking compatibility

We train one small classifier per component to predict the whole-image group from its template scores. We accept its predictions only if both classifiers trained with seeds 42 and 7 agree with the independent scene vote on at least 90% of healthy validation photos. The upper label qualified and the lower label did not. The group discovery is shared, with its default seed 42. The two classifier seeds do not represent independent runs of every step.

Weak matches and unusual displacement mark expected or observed locations. Otherwise we compare the registered photograph with the selected group average. We threshold the smoothed appearance error using the maximum at each pixel on healthy validation images plus five intensity units. A warning must then exceed the largest surviving area on healthy training photos. A label conflict also marks the scene pixels whose average colors differ between variants, excluding the observed components, and the varying part of the matched label itself.

The initial version restricted surface warnings to the varying region without an area check. It flagged 33 healthy bottles. We changed both the support and area calibration after reviewing these failures, so the comparison is retrospective.

## Bottle logical localization

| Method | Pooled Dice (%) | Mean per defective photo (%) | Overlap / 142 | Healthy alarms / 94 |
|---|---:|---:|---:|---:|
| Previous conserved foreground, seeds 42 / 7 | 22.595 / 19.837 | 17.753 / 15.298 | 57 / 58 | 1 / 3 |
| Initial surface rule with compatibility | 82.401 | 70.197 | 124 | 33 |
| Revised surface and placement only | 61.856 | 55.042 | 102 | 0 |
| Also compare the strongest template with the scene | 83.065 | 69.899 | 124 | 0 |
| Also use learned compatibility instead, either seed | 83.065 | 69.899 | 124 | 0 |

Compatibility recovered 22 logical cases. Direct template comparison matched the neural classifier. These results support the value of the relationship, but do not establish that neural classification is necessary. A missing illustration can still trigger a warning for the entire label. Partial changes to liquid appearance remain difficult.

Both upper-label classifiers agreed with the scene vote on 54 of 54 healthy validation photos. The lower-label classifiers agreed on 24 and 20. Although the initial and revised surface rules each overlapped 124 defects with compatibility enabled, the revision lost five overlaps and recovered five others.

## Five-product standalone logical results

| Collection | Pooled Dice (%) | Mean per defective photo (%) | Overlap | Healthy alarms |
|---|---:|---:|---:|---:|
| Juice bottle | 83.065 / 83.065 | 69.899 / 69.899 | 124 / 124 of 142 | 0 / 0 of 94 |
| Breakfast box | 72.863 / 73.536 | 66.576 / 66.917 | 72 / 72 of 83 | 0 / 0 of 102 |
| Screw bag | 81.116 / 80.405 | 68.492 / 69.663 | 132 / 130 of 137 | 10 / 14 of 122 |
| Splicing connectors | 87.389 / 87.395 | 55.052 / 55.090 | 86 / 86 of 108 | 0 / 0 of 119 |
| Pushpins | 91.545 / 91.168 | 73.439 / 72.080 | 78 / 78 of 91 | 0 / 0 of 138 |
| All five | 81.737 / 81.643 | 66.780 / 66.903 | 492 / 490 of 561 | 10 / 14 of 575 |

We reloaded all five collections for the new branch with their existing discovered groups. Only bottles qualified. All 236 bottle pixel-count rows matched the prototype in both runs. The other four collections retained their previous scores. We checked reference areas on all 1,136 photos.

Pooled logical Dice across all five collections rose from 75.732 / 75.460%. Breakfast boxes remain below 80% individually. The standalone experiment still uses designed selection, registration and scoring rules. Structural and combined localization were outside this test. The stronger hybrid pipeline remains unchanged.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --variant-templates "${roots[@]}"
python -m unittest discover -s tests -p test_site_variant_templates.py
```

The four columns show placement and surface only, direct compatibility and learned compatibility at seeds 42 and 7. The aggregate uses the learned columns where qualified and the earlier patch location pipeline elsewhere.
