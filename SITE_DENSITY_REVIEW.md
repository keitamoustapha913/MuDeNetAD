# Can the same learned texture check recover defects the inventory missed?

The [standalone texture experiment](SITE_GLOBAL_DENSITY.md) missed most physical defects, but found two damaged connector wires where the [previous pipeline](SITE_ITEM_DENSITY.md) marked nothing. The wire occupies a small area against a highly textured background. In both photos the model responded strongly to a local color and texture combination on the wire.

## A shared check with no component coordinates

The [optional review](normal_parts/site_density_review.py) trains the same normalizing flow separately on each product. It looks across the entire frame. All five collections use the same sampling, training, calibration and decision rules. The review only examines blank predictions.

We fit on healthy training photos at sorted indices 0, 12, 24 and so on. We estimate the maximum unsmoothed score on healthy validation images and the disjoint training subset at indices 1, 13, 25 and so on. Including these additional healthy examples matters. On pushpins one of them reached 3.28 and 4.81 times the validation maximum in the two runs.

We require the largest raw score to exceed twice that healthy maximum. We outline grid cells above one third of the current peak. These ratios are engineering choices informed by benchmark errors. A simple contrast check between opposite neighboring pixels also responded to ordinary edges. Recomputing the network at every pixel near the peak produced inconsistent outlines. We kept the four-pixel grid.

## Threshold sensitivity

All three margins recovered the same two connector photos in both runs. The lower margin also raised two additional healthy alarms per run. At 2.0 and 2.25 times the healthy maximum no other photos changed.

| Connector photo | Annotated pixels | Predicted pixels, seeds 42 / 7 | Correct pixels | Dice (%) |
|---|---:|---:|---:|---:|
| 003 | 131 | 176 / 208 | 89 / 85 | 57.98 / 50.15 |
| 040 | 247 | 448 / 176 | 190 / 115 | 54.68 / 54.37 |

Mean structural Dice across 85 damaged connectors rose from 59.186 / 59.620% to 60.512 / 60.850%. Structural misses fell from eight to six. Across the five collections, 28 of 432 damaged products had zero overlap in each run. All 15 pooled targets still passed at both seeds.

## Verification and limits

We checked class order, truth areas and overlap bounds for all four variants across 1,568 photos per seed. The paired evaluation reused upstream predictions and cached full-image scores for all five products. A fresh fit from disk reproduced every connector row for all four variants at both seeds. Only connectors contributed recoveries. These results show that a model trained without product-specific locations can add useful evidence here. They leave the full detector dependent on earlier specialized checks. The experiment is retrospective and does not establish generalization to new collections.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --density-review
python -m unittest discover -s tests -p test_site_density_review.py
```
