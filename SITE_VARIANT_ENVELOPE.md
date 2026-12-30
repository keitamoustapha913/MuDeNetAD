# Which parts of a broad warning are actually visible?

The [partial color network](SITE_CHROMA_PROFILE.md) improved the length of warnings. A second problem remained. When a label moves, a fixed average outline can highlight the label and omit the liquid visible at its previous position. Removing the entire label loses defects inside the label itself.

## Comparing boundaries

The [edge comparison](normal_parts/site_variant_envelope.py) uses the existing registered images and discovered rectangles. It acts only on complete variant warnings, preserving partial color predictions. Only juice bottles qualified.

- We fit a pair of edges near each rectangle, favoring strong responses at both ends and allowing the separation to range from 90% to 135% of its learned height. We remove the area between these edges from the convex hull of the variant mask.
- Where variant differences fade, we allow an extension on the wider end of the hull. The margin is half the height of the shortest discovered component. We explored margins of zero, four, eight and twelve grid pixels on the development benchmark.
- We restore details inside component rectangles where variation across normal appearance groups exceeds the lower quartile of variation in the original mask. This restored one logical and one physical overlap per run.
- The final version extends the outline only for complete color loss or a good match to a normal appearance group. We take the smallest median absolute color error across groups on the visible part of the mask. The maximum healthy training and validation error sets the limit.

| Bottles, seeds 42 / 7 | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous | 82.369 / 82.295 | 55.887 / 57.847 | 78.003 / 78.178 |
| Tracked edges | 83.512 / 83.431 | 56.778 / 59.139 | 79.133 / 79.352 |
| Extension | 85.264 / 85.175 | 55.248 / 57.843 | 80.284 / 80.552 |
| Restore detail | 85.262 / 85.173 | 55.014 / 57.519 | 80.221 / 80.485 |
| Conditional extension | **85.262 / 85.173** | **56.119 / 58.522** | **80.496 / 80.727** |

The final version reviewed 47 / 45 bottles. Mean combined Dice per defective bottle rose from 54.021 / 55.621% to 54.910 / 56.550%. Overlap remained at 177 / 184 of 236 defective bottles. Thresholds and boundary choices were informed by benchmark errors. The last two reviews use learned regions with engineered geometry operations.

## How sensitive are the targets to one photo?

For every product and seed, we removed each test photo in turn from the pooled counts, keeping predictions fixed. The following minima include healthy alarms. This checks sensitivity to individual photos without retraining. It cannot replace independent testing.

| Product | Lowest logical Dice (%) | Lowest combined Dice (%) |
|---|---:|---:|
| Juice bottle | 85.148 / 85.059 | 80.343 / 80.578 |
| Breakfast box | 82.562 / 83.406 | 80.079 / 80.293 |
| Screw bag | 93.651 / 89.667 | 90.773 / 86.934 |
| Pushpins | 87.777 / 88.256 | 80.974 / 80.268 |
| Splicing connectors | 84.730 / 85.597 | 80.638 / 80.474 |

## Reproduction

The final policy includes the [compartment footprint](SITE_CELL_FOOTPRINT.md) and all preceding reviews. The five-product report combines in-memory per-photo counts after evaluating each stage. The first column is the preceding model.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --envelope ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
