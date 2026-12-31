# When the crop hides a cut

Breakfast boxes accounted for 31 of 63 missed physical defects in the first standalone run. Many involved small changes on fruit. In a prototype trained to spot mismatched patch statistics, none of the missed regions beat the healthy validation maximum. We next estimated how likely each combination of color and texture is in healthy photos.

The system reuses change prediction to discover recurring regions and a classifier trained with artificial edits to choose between them. Only breakfast boxes qualified. The selected region includes fruit, white tray and shadows. Every third healthy training photo contributes local descriptors throughout this region to two [neural density models](normal_parts/site_item_density.py). They learn a joint distribution over 18 color and texture measurements. Each model sees the same samples with a different random initialization.

## Why the search boundary matters

A fruit can touch the edge of the selected crop. A distance transform then sees no background beyond that edge. In two healthy test photos the largest warning appeared right on the top row. These edge responses also raised the healthy validation maximum, hiding smaller defects.

We threshold saturation automatically in each crop, close small gaps with a 13-pixel square and require over 22 pixels of distance from the remaining background. The correction also requires at least 22 pixels from the crop boundary. We sample every third pixel, zero excluded scores and average over an 11 by 11 grid window. Both networks must beat their own healthy validation maximum at the same location.

| Search | Healthy maximum for model 42 | Healthy maximum for model 7 | Newly located damaged boxes |
|---|---:|---:|---:|
| Allow crop edge | 14.07 | 32.05 | 0 |
| Exclude crop edge | 12.46 | 6.63 | 3 |

With the boundary excluded, the individual models flagged two and one healthy boxes respectively. Requiring agreement kept all 102 healthy boxes clear. The smaller of the two normalized scores defines the outline. We keep the connected region around its peak above 30% of peak strength. A 60% control recovered the same photos with lower average Dice. Only empty previous predictions can change.

| Damaged box | True pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 057 | 1,979 | 1,368 | 1,049 | 62.68% |
| 058 | 1,090 | 1,044 | 773 | 72.45% |
| 059 | 823 | 1,485 | 621 | 53.81% |

The shared decision improves mean structural Dice by 2.10 percentage points in each prior run. The two results share the same new predictions. A separate fit reproduced all 275 breakfast box records exactly. Earlier stages used archived counts. The saturation rule, margin, smoothing and outline choices remain engineered and development used test feedback. [Five-product results](FIVE_PRODUCT_PROGRESS.md) describe the remaining misses.

## Reproduce in the vision environment

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.interior_flow "${roots[@]}" | cmp - normal_parts_interior_flow_results.json
python -B -m normal_parts.interior_flow --allow-border .artifacts/cross/breakfast_box
python -B -m normal_parts.interior_flow_results "${roots[@]}"
```

For live inference, fit `normal_parts.interior_flow.inspector(root)` once per product and pass it the image and previous boolean mask after the repeating texture stage.
