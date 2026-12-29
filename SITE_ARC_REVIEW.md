# Does a warning follow the shape of the damaged part?

The [five-product audit](SITE_INVENTORY_TOTALS.md#checking-the-counts-and-sensitivity) found one especially fragile result. Removing screw bag 061 reduced structural Dice below 85% at both seeds. That photo contained a large, accurately localized defect. Several smaller errors elsewhere involved rectangular warnings on broken circular parts. They included empty space inside and around the ring.

## Reusing learned geometry

The [angular gap network](SITE_ARC_GAP.md) learns from synthetic missing sectors in healthy components. Previously it reviewed broad inventory warnings. The new stage also examines small existing masks near a detected center. It uses the brightness profile learned from healthy parts to estimate the inner and outer radii. These were 15 and 22 pixels in both runs.

We expand the radial band by 20% inward and 10% outward for uncertainty. If at least 75% of the warning is already inside the band, we leave it alone. For the other candidates we use the gap network's angular outline only if the selected score exceeds its maximum on eligible healthy validation parts. The candidate size, distance and shape checks are engineered. The models receive no defect labels during training. Benchmark errors informed the development choices.

## Comparing the decision rules

All three options use the same neural outline. They differ in what triggers replacement. The direct option measures the brightness drop across neighboring angles. The joint option multiplies it by the neural probability. The neural option uses the network's strongest angular response.

| Option | Pooled structural Dice | Mean per damaged bag | Lowest pooled Dice after omitting one photo |
|---|---:|---:|---:|
| Previous | 85.073 / 85.520% | 76.759 / 76.521% | 84.046 / 84.532% |
| Direct | 85.073 / 85.520% | 76.759 / 76.521% | 84.046 / 84.532% |
| Joint | 85.254 / 85.819% | 77.203 / 76.969% | 84.240 / 84.851% |
| Neural | **86.019 / 86.365%** | **78.938 / 77.980%** | **85.062 / 85.436%** |

The [neural replay](site_arc_review_counts.csv) changed seven and six damaged masks at seeds 42 and 7. On photo 047 Dice rose from 40.12 / 33.98% to 76.53 / 76.86%. On 039 at seed 7 it fell from 42.07% to 35.94%. That annotation covers nearly the entire ring. Restricting the prediction to the broken sector lost correct pixels. At seed 7 total overlap across damaged bags decreased by 547 pixels while predicted area fell by 4,132 pixels. This tradeoff increased Dice. All logical and healthy predictions were unchanged.

We refitted the angular network on the existing compact part detector and repeated the review of all 341 bags per seed. The resulting masks matched pixel for pixel. The upstream predictions came from the [verified accessible area runs](SITE_ACCESSIBLE_AREA.md). Use the [shared command](SITE_INVENTORY_TOTALS.md#reproduction) with `--arc-review neural`, `--arc-review direct` or `--arc-review joint`. This remains a paired replay on the development benchmark.

## Fresh runs

Fresh fits at seeds 42 and 7 of the full inventory pipeline through the neural angular review reproduced all 682 archived rows (341 per seed). Each photo identifier occurred once per seed and the predicted, annotated and overlapping pixel counts agreed exactly. This checks counts, which do not by themselves prove pixelwise mask identity.
