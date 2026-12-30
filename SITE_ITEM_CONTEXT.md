# Does an item look different near its edge?

After the [reflection review](SITE_GAP_CONTEXT.md), 24 and 26 of 90 damaged breakfast boxes still had no correctly localized pixels. Many misses were inside the compartment with three repeated items. A dark patch near the center and an equally dark patch at the boundary can have different explanations. We tested whether learning that difference helps detect damage.

## What the network learns

The [item review](normal_parts/site_item_context.py) reuses the existing regional layout and estimates item centers from boundary votes. No one supplies the coordinates of the compartment or the items. Every third healthy training photo supplies three crops, for 351 crops from 117 photographs. The radius comes from the repeated regions, 72 pixels here.

The [normalizing flow](normal_parts/site_item_density.py) estimates how unusual a combination of 18 local color and texture measurements is. We give each of its six layers the horizontal offset, vertical offset and distance from the detected center on the normalized crop grid. This lets the model learn different expectations at different positions. We fit for 1,200 batches per initialization, using no real damage examples.

For each model we divide the smoothed score map by its highest response across 62 healthy validation boxes. We take the median normalized response on each patch across three fits. A value above one requires at least two models to agree at the same location. The two groups use seeds 42–44 and 7–9. The groups share training data. They are not independent test collections.

We only fill empty predictions. The neural vote selects one item and a peak within it. To estimate the extent we compare neighboring patches with the three closest normal examples and keep the connected region above half the peak location's distance score. The nearest-neighbor calculation only runs on selected items. The search is limited to the inner part of the crop to reduce edge responses, which can exclude real damage.

## Breakfast-box replay

The earlier regional run and the reflection replay supplied the incoming predictions. Both groups preserved all logical predictions. Scores are in group order 42 and 7. Means give the same weight to each damaged photo.

| Model | Pooled structural Dice | Mean structural Dice | Structural hits out of 90 | Healthy alarms out of 102 |
|---|---:|---:|---:|---:|
| Incoming | 88.274 / 87.001% | 51.330 / 48.803% | 66 / 64 | 0 / 0 |
| Single model without position | 88.140 / 87.064% | 53.651 / 52.629% | 69 / 69 | 3 / 1 |
| Single model with distance only | 88.314 / 86.863% | 53.560 / 50.868% | 69 / 67 | 1 / 3 |
| Single model with position and distance | 88.351 / 86.890% | 54.332 / 51.629% | 70 / 68 | 0 / 1 |
| Three models without position | 88.334 / 86.726% | 54.336 / 52.724% | 70 / 70 | 1 / 4 |
| Three models with zeroed position channels | 88.387 / 87.062% | 54.986 / 51.810% | 71 / 68 | 0 / 1 |
| Three models with position and distance | 88.333 / 87.105% | 53.560 / 52.535% | 69 / 69 | 0 / 0 |

The vote suppressed the healthy alarm in the second group but lost a correct warning on photo 058 in the first. Mean combined Dice per defective photo reached 70.861 / 70.191%, up from 69.700 / 68.249%. Pooled combined Dice reached 91.455 / 91.016%. The remaining 21 complete structural misses in each group matter despite the high pooled score.

| Recovered structural photo | Seed group | Predicted pixels | Annotated pixels | Overlap |
|---|---|---:|---:|---:|
| 051 | 7 | 3,291 | 3,257 | 1,800 |
| 054 | 7 | 642 | 772 | 567 |
| 057 | Both | 1,636 | 1,979 | 1,212 |
| 060 | Both | 1,063 | 506 | 499 |
| 064 | Both | 774 | 1,133 | 668 |

The three-model vote without position found one more damaged photo per group but flagged one and four healthy boxes. This comparison favors spatial context for avoiding false alarms. It does not show a uniform improvement in defect overlap. The mask boundaries, the definition of the crop and the voting rule still use engineered decisions. Benchmark feedback informed these comparisons. This experiment provides no independent evidence of generalization to new products.

A second control kept exactly the same network width and initialization but replaced all three position inputs with zeros. It beat the positioned vote in the first group and lost in the second. The one healthy alarm in the second group was photo 053. The evidence supports a gain over the incoming detector but cannot establish that position information consistently improves localization.

A fresh fit using the saved review and the same incoming predictions reproduced all eight changed pixel-count triples and both sets of category metrics. This check covers the item branch. It does not verify the full five-product command.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order. The new option extends `--gap-context` only for the existing regional route. That route selects breakfast boxes on this benchmark.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --item-context "${roots[@]}"
python -m unittest tests.test_site_item_context tests.test_site_item_density
```

For controls call `site_item_context.review(images, group, occupied, mode=mode, starts=starts)` on the same incoming masks. Use one or three starts and modes `plain` (no position inputs), `radius`, `xy` (two offsets and distance) or `zero` (three zero inputs). The occupied array records which photos already have a warning in each seed column. The review does not receive test labels.

## Fresh verification on 275 breakfast boxes

The breakfast box stage of the full evaluation reproduced 53.560 / 52.535% mean structural Dice, up from 51.330 / 48.803% at the [preceding stage](SITE_GAP_CONTEXT.md#fresh-verification-on-breakfast-boxes). The review recovered three and five damaged boxes, leaving 21 of 90 with no overlap in each run. Pooled structural Dice reached 88.333 / 87.105% and combined Dice reached 91.455 / 91.016%. Both runs overlapped all 83 logical cases, with no alarms on 102 healthy boxes. These results verify this category only.

## Complete five-product verification

The full `--item-context` evaluation completed successfully on 1,568 photographs. Pairs give seeds 42 and 7. Pooled Dice includes healthy predictions. Mean combined Dice gives equal weight to all defective photographs.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) |
|---|---:|---:|---:|---:|
| Juice bottle | 85.925 / 85.976 | 86.182 / 86.070 | 85.961 / 85.989 | 78.072 / 78.097 |
| Breakfast box | 92.428 / 92.254 | 88.333 / 87.105 | 91.455 / 91.016 | 70.861 / 70.191 |
| Screw bag | 92.285 / 92.327 | 85.870 / 85.224 | 92.157 / 92.186 | 80.701 / 81.240 |
| Splicing connectors | 93.424 / 93.310 | 86.845 / 86.640 | 93.084 / 92.966 | 72.093 / 71.681 |
| Pushpins | 91.854 / 91.480 | 85.745 / 85.466 | 91.751 / 91.380 | 82.266 / 81.505 |
| All five | 91.609 / 91.535 | 87.539 / 86.706 | 91.203 / 91.049 | 76.960 / 76.756 |

All 15 pooled thresholds passed in both runs. Against the [previous checkpoint](SITE_GAP_CONTEXT.md#complete-five-product-verification), overlap rose from 367 / 364 to 370 / 369 of 432 damaged products. The additional hits came from breakfast boxes. Mean structural Dice increased from 66.419 / 65.647% to 66.884 / 66.425%. The detector still missed 62 / 63 damaged products. It overlapped all 561 logical cases and flagged none of the 575 healthy products. This hybrid model has benefited from benchmark feedback. The controls above do not establish that position information itself caused the improvement.
