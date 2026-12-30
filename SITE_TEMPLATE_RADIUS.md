# Recognizing a familiar component at the wrong size

The [outer matching experiment](SITE_OUTER_MATCH.md) found the expected parts but could highlight an unrelated area when another part was much larger than usual. The first run missed all 11,782 annotated pixels on damaged bag 061. The extra part had a familiar outline at an unfamiliar scale.

## Transferring the learned size

The [new review](normal_parts/site_template_radius.py) averages brightness at each distance from the center of the normal half-resolution component template. The brightest band supplied a radius of 10 grid cells. The inventory supplied the expected count of four. These estimates replace the separate population discovery step of the [earlier ring experiment](SITE_RING_SCALE.md).

Using every fourth healthy training photo, we sample brightness in 128 directions around candidate centers. Two networks learn from profiles stretched or compressed to simulate larger or smaller parts. Both see ordinary candidates as negatives. The search uses gradient voting and refines centers near smooth openings.

The control requires an inner edge farther from the center than observed on eligible validation parts. The larger-part network uses the same edge strength check and must exceed the strongest eligible healthy validation score or zero, whichever is higher. The strongest subsequent drop in brightness supplies the outer boundary.

Using that same strength check for small parts would have triggered on 4 / 7 healthy photos. A small opening can resemble a reflection. We require edge strength at least as high as the median among the expected validation components, an inner edge closer than the median, and a neural score above the calibrated cutoff. A bright band around the selected center supplies the outline. A larger-part prediction takes priority. The search and outline assume approximate rotational symmetry, and the decision rules were developed with benchmark feedback.

## Paired replay on 341 screw bags

Each pair gives seeds 42 and 7. A hit means at least one correctly highlighted pixel. Pooled scores include healthy alarms.

| Review | Structural Dice (%) | Mean per damaged photo (%) | Hits out of 82 | Combined Dice (%) |
|---|---:|---:|---:|---:|
| Incoming | 28.828 / 27.224 | 32.693 / 31.396 | 44 / 43 | 92.372 / 88.477 |
| Direct radius check | 42.932 / 40.414 | 37.649 / 36.792 | 48 / 46 | 92.647 / 88.866 |
| Larger-part network | 45.493 / 40.707 | 39.316 / 37.850 | 49 / 47 | 92.862 / 88.963 |
| Both networks | 47.731 / 41.288 | 41.178 / 39.765 | 50 / 49 | 92.952 / 88.973 |

The direct check explains much of the gain. It also replaced one logical warning, reducing pooled logical Dice to 93.654 / 89.757%. The two networks together changed only nine damaged bags at each seed. Logical Dice stayed at 93.742 / 89.839% and healthy alarms at 6 / 5 of 122.

On photo 061 the new mask covered 11,063 correct pixels out of 11,064 predicted. On photo 070 it covered 625 of 685 annotated pixels. On photo 066 the opening belongs to an elongated object, so the circular outline only covered 870 of 1,752 annotated pixels.

False alarms on healthy bags still contribute 45,590 / 73,147 pixels to the denominator. The detector also missed every annotated pixel on 32 / 33 damaged bags. Pooled structural Dice remains below 85%.

## Reproduction

The refitted larger-part stage reproduced the prototype counts for every test bag at each seed. The smaller-part stage changed photos 066 and 070. The [five-product replay](FIVE_PRODUCT_PROGRESS.md#latest-experimental-results-with-learned-layouts) retains the previous results for the four collections outside this inventory route. The two seeds share the same test collection.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.site_inventory_route --template-radius \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{splicing_connectors,pushpins}
```
