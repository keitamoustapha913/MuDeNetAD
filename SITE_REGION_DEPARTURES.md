# How much of a compartment is defective?

In one breakfast box a thin foreign object covered 675 pixels. The [previous standalone system](SITE_CHROMATIC_SHIFT.md) highlighted 74,624 pixels. Similar broad warnings made this collection the largest contributor to structural pixel errors across the five products. A compartment can have unusual content while most of its pixels are perfectly normal.

## Learning a smaller outline

The [regional review](normal_parts/site_region_departures.py) works inside the existing patch-location branch. Its inputs are discovered regions, normal photos and previous warnings. It does not read product names or ground truth.

* In a region with a stable item count, we learn typical center positions along the region's longer axis. If two centers are unusually close along that axis, we try one extra candidate and keep the arrangement closest to the learned positions. This helps when a small fragment earns a higher center score than an intact item.
* Each patch carries brightness, color differences, texture at three scales and distance to the nearest center. A neural classifier learns to distinguish normal combinations from synthetic changes to features, texture and distance. A second network checks whether the mixture of item types is consistent with the normal inventory.
* In a region split into materials, the classifier uses distance from the region boundary. Synthetic changes include color shifts and texture loss. A separate brightness and texture check looks for unusually large smooth dark patches.
* Healthy validation photos calibrate the strength of connected warnings. We require stronger evidence to flag an otherwise unmarked photo. We preserve small warnings and warnings mainly outside the region. When both adjacent materials trigger a warning but the material classifier assigns over 80% of the compartment to one of them, we mark the displaced material's region.

The object search, thresholds, synthetic changes, fallback for bright textured gaps, dark patch check and decision rules are engineered. We inspected test errors during development. These are retrospective results on this benchmark.

## Breakfast box results

Pairs show seeds 42 and 7. Both use the same 275 photos.

| Metric | Previous | Regional review |
|---|---:|---:|
| Pooled logical Dice | 84.757 / 85.140% | 85.783 / 86.828% |
| Pooled structural Dice | 72.726 / 73.394% | 87.260 / 86.103% |
| Pooled combined Dice | 81.661 / 82.130% | 86.115 / 86.662% |
| Mean structural Dice per damaged photo | 24.359 / 25.330% | 33.286 / 32.785% |
| Complete structural misses out of 90 | 57 / 55 | 50 / 50 |

The opening example fell to 3,614 and 3,460 predicted pixels, still covering all 675 annotated pixels. Across all structural examples, the review removed 582,635 and 517,057 false-positive pixels but also lost 10,198 and 12,215 true-positive pixels in aggregate. Individual Dice never decreased. Both runs retained all previously overlapping cases and no healthy box triggered an alarm.

Without the final material dominance rule, structural Dice was 85.735% and 86.103%. The rule changed one damaged photo at seed 42 and one logical photo at seed 7. Removing each damaged photo in turn from the final evaluation gave minimum pooled structural scores of 86.503% and 85.259%. This test does not address the influence of a group of similar large defects. More than half the damaged boxes still had no overlap.

## Five-product standalone results

| Pooled metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical Dice | 88.023% | 87.950% |
| Structural Dice | 80.126% | 79.112% |
| Combined Dice | 87.280% | 87.108% |

Twelve of 15 pooled targets pass at both seeds. Juice bottles, screw bags and pushpins still fall short on structural Dice. Across all products, 180 and 184 of 432 damaged photos had no overlap. Logical misses stayed at 61 and 63 of 561, with 10 and 14 alarms on 575 healthy products. Mean combined Dice per defective photo was 58.337% and 57.774%.

## Verification

We ran the breakfast box branch using cached photos and then reloaded the images for a second run with the final material rule and subsequent color review. All predicted, reference and overlapping pixel counts agreed except for the two material decisions described above. The color review made no further changes. We used the existing discovered group and the earlier results for the four other products, checked all 1,568 reference areas and recomputed totals using a second evaluator. This was not a fresh end-to-end retraining.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --regional-departures "${roots[@]}"
python -m unittest discover -s tests -p test_site_region_departures.py -q
python -m unittest discover -s tests -p test_site_material_interleaving.py -q
```
