# How far should a connector size warning extend?

A size mismatch between two supports was the largest source of incorrectly marked pixels in the [paired support detector](SITE_BORDER_LINK.md) on logical connector cases. Its earlier rule extended the same warning distance on both edges. A wire near one edge can make a change on that side unlikely.

## Predicting the available space

The [new model](normal_parts/site_link_edit.py) trains two small networks on healthy photos with two detected supports and a visible link. One sees the link color. The other sees the opposite support's height and where the link meets it relative to its center. Both also know which side they are predicting. Neither receives the target support's dimensions as input.

Each network predicts height and the 10th and 90th percentiles of the distances from the attachment to the upper and lower boundaries. Training uses a smooth absolute error for height and quantile loss for the four margins. At inference we compare the measured height to the prediction. If the partner and color checks both fire, the partner supplies the estimate.

To mark a possible extension we use the gap between each observed margin and its predicted upper bound. For a reduction we use the gap to the lower bound. We clip the proposed change to the predicted height difference. The existing span mask, support depth, minimum width and geometric projection are engineered. Discovery still uses the earlier reciprocal region and bridge checks.

The original threshold was the largest healthy validation error. That produced one and five healthy test alarms. After inspecting those errors we used the largest error across healthy training and validation observations plus two pixels, allowing a pixel at each measured boundary. This choice is retrospective. The zero healthy alarms below require independent confirmation on new photos.

## What improved?

A fresh fit produced the following logical Dice results at seeds 42 and 7. The size subset contains the 21 logical photos flagged by the original size check. It is defined by the previous detector. Partial pooled Dice excludes the 14 whole-frame annotations and includes all healthy photos.

| Size check | Mean on size subset | Partial pooled | All logical pooled | Mean per logical photo |
|---|---:|---:|---:|---:|
| Original rule | 73.51 / 73.38% | 83.99 / 83.90% | 94.01 / 93.98% | 75.64 / 75.54% |
| Predict from color, symmetric outline | 70.08 / 70.01% | 83.66 / 83.59% | 94.01 / 93.99% | 74.98 / 74.89% |
| Include partner, symmetric outline | 75.34 / 75.35% | 84.35 / 84.29% | 94.13 / 94.11% | 76.00 / 75.93% |
| Include partner and learned margins | 85.86 / 85.41% | 87.40 / 87.24% | 95.39 / 95.33% | 78.04 / 77.88% |

All variants overlapped the same 95 of 108 logical cases and flagged zero of 119 healthy photos. The benefit came from outlining existing detections. Warnings on physically damaged connectors rose from 9 to 18 and 15 of 85. Those counts alone do not measure structural localization.

## Five-product comparison

The [routing experiment](normal_parts/site_set_route.py) first tries mobile discovery and uses the [contextual length model](SITE_SPAN_EDIT.md) at 0.25 when available. If mobile discovery declines, we try paired discovery. The remaining collections use the previous regional repair and signed pattern fallback. Fresh qualification runs selected bags for mobile discovery and connectors for paired discovery. Bottles, boxes and pins all declined paired discovery. The table reuses the saved in-memory predictions for each path. The earlier global coverage rule remains in the connector path.

| Paired option | Pooled logical Dice | Mean logical Dice | Hits of 561 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|
| None | 58.94 / 61.76% | 38.69 / 38.94% | 380 / 369 | 28 / 28 |
| Original rule | 71.21 / 73.01% | 49.77 / 50.62% | 419 / 422 | 26 / 26 |
| Color | 71.15 / 72.96% | 49.64 / 50.49% | 419 / 422 | 26 / 26 |
| Include partner | 71.25 / 73.04% | 49.83 / 50.69% | 419 / 422 | 26 / 26 |
| Include learned margins | 71.44 / 73.24% | 50.23 / 51.07% | 419 / 422 | 26 / 26 |

Most of the aggregate improvement came from reusing paired discovery. The incremental improvement from the new learned margins is smaller. This experiment remains below 80% pooled logical Dice across the five products. It does not show generalization of the paired model to a second product.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_link_edit_check "$CONNECTORS"
python -m normal_parts.site_set_route "${roots[@]}" --links
python -m unittest tests.test_site_link_edit tests.test_bridge tests.test_site_border_link tests.test_site_set_edit
```

The stronger shared inventory pipeline has a separate optional refinement. Add `--link-edit` to the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction). It updates an outline only if the final incoming prediction exactly matches the original size warning and the learned model also finds a size mismatch. This preserves corrections already made by other checks. Omitting the option retains the prior behavior.

## Fresh verification in the shared inventory pipeline

Training with the original inventory flags plus `--link-edit` yielded [624 connector records](site_link_edit_counts.csv). Compared with [the previous records](site_wire_profile_counts.csv), 20 and 21 logical photos changed. Dice improved on 14 and 18 photos and decreased on 6 and 3. The largest declines were 0.73 and 0.17 percentage points. All 119 healthy and 85 physical damage records at each seed retained identical predicted area, annotated area and intersection. This checks counts rather than pixel identity.

| Connector metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical Dice | 95.4391% | 95.3802% |
| Mean logical Dice | 87.0010% | 86.8296% |
| Structural Dice | 88.3794% | 87.9454% |
| Combined Dice | 95.0653% | 94.9857% |
| Mean combined Dice | 82.1022% | 81.4975% |

Run `python -m normal_parts.site_inventory_audit --link-edit --cut-extent "${roots[@]}"` to combine these records with the selected breakfast box outlines and the three unchanged collections. The audit verifies the annotation areas against the original photos and checks consistency of predicted and intersecting pixel counts. Both seeds passed all 15 pooled targets, including every single-photo omission. The omission result applies only to pooled targets. The mean combined score at seed 7 cleared 80% by just 0.0125 percentage points.
