# Evaluating one shared inventory predictor

This experiment asks whether a shared training call can discover how to inspect a collection without receiving a category name or component coordinates. Each collection gets its own fitted weights. The order and acceptance checks for the five representations are still hand designed.

1. Look for [recurring occupied positions](SITE_MASS_GEOMETRY.md).
2. Try [freely moving components](SITE_MOBILE_MATERIAL.md), including the check for absent parts.
3. Learn [persistent material regions](SITE_REGION_INVENTORY.md) and check which appearances occur together.
4. Look for [mutually predictive supports](SITE_BORDER_LINK.md) using centered foreground colors.
5. If all four decline, align the healthy examples, estimate motion within appearance groups, and use the existing MotionSlots network to find parts that move together. Require a stable foreground and a usable component model. Train ContextNet to predict hidden components and calibrate PixelNet on healthy validation images. Use the existing quantized score cutoff of 160/255.

The motion step reuses the existing detector. Its contribution here is making that model available through the same discovery procedure as the other four. If no representation qualifies, report an abstention and withhold the aggregate.

## What to measure

The diagnostic command compares multiple intermediate masks. The end-to-end command calls only `Inventory.predict(image)`. That same mask is scored against every applicable annotation, with no defect type supplied to the model. Pooled Dice counts healthy false positives once per evaluation. Per-photo Dice averages only defective photos. A complete miss has zero overlap. Structural alarms alone cannot establish localization.

```bash
python -m normal_parts.site_mobile_material_check "$JUICE" "$CONNECTORS" --patterns --presence --motion
python -m normal_parts.site_inventory_check "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" "$JUICE"
python -m unittest tests.test_site_motion_inventory tests.test_site_border_link tests.test_bridge tests.test_reciprocal tests.test_site_material_codes tests.test_site_mobile_material tests.test_site_region_inventory tests.test_site_correspond_flags
```

The earlier shared diagnostic with patterns and presence alone declined bottles and connectors at both seeds. It selected regions for boxes, moving components for bags and stable positions for pins. These measurements use the same retrospective development benchmark as the [complete hybrid detector](FIVE_PRODUCT_PROGRESS.md). Its scores cannot be transferred to this experiment.

## Logical localization by selected representation

This comparison combines the unchanged branches from three diagnostic commands. The first three branches took precedence in the run with `--patterns --presence`. The two previously declined collections were refitted through the full sequence with `--patterns --presence --motion`. All measurements are from real test photographs at seeds 42 / 7. Healthy alarms contribute to pooled Dice.

| Product | Selected representation | Logical Dice | Mean per logical photo | Complete misses | Healthy alarms |
|---|---|---:|---:|---:|---:|
| Juice bottles | Motion groups | 85.285 / 86.894% | 83.343 / 85.560% | 6 / 1 | 6 / 7 |
| Breakfast boxes | Material regions | 86.994 / 83.958% | 81.736 / 77.181% | 2 / 5 | 0 / 0 |
| Screw bags | Mobile inventory | 88.882 / 90.223% | 72.520 / 74.386% | 5 / 4 | 10 / 5 |
| Pushpins | Fixed sites | 91.398 / 91.629% | 85.483 / 86.287% | 0 / 0 | 0 / 0 |
| Splicing connectors | Paired supports | 94.008 / 93.980% | 75.643 / 75.544% | 13 / 13 | 0 / 0 |

All ten pooled logical comparisons exceed 80%. The lower per-photo results on bags and connectors show why a pooled score alone is insufficient. The preliminary end-to-end seed 42 results also expose a gap in physical damage localization. Structural Dice was 46.32% for boxes, 1.79% for bags and 15.60% for pins. These branches were designed to inspect inventory. Treat the results as a baseline for adding physical damage detection.

## First complete pass through the shared predictor

The seed 42 run used the default end-to-end command above. It includes all 1,568 photographs. Subsequent experiments on [region size](SITE_REGION_EXCHANGE.md) and [partly visible components](SITE_PARTIAL_COMPONENT.md) are disabled in this baseline.

| Product | Logical Dice | Structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| Juice bottles | 85.285% | 74.405% | 83.917% | 10/94 |
| Breakfast boxes | 86.994% | 46.321% | 76.428% | 56/90 |
| Screw bags | 88.882% | 1.794% | 78.873% | 61/82 |
| Pushpins | 91.398% | 15.600% | 89.696% | 67/81 |
| Splicing connectors | 94.008% | 13.952% | 89.890% | 76/85 |
| Pooled | 89.285% | 36.006% | 82.102% | 270/432 |

There were 26 logical misses and 16 healthy alarms. Average per-photo Dice was 79.327% for logical defects, 19.900% for structural defects and 53.474% across all 993 defective photos. Large logical masks dominate the pooled combined score. None of the five structural scores reached 85%.

## Second complete pass through the shared predictor

Seed 7 used the same default command, evaluation photos and settings. No product declined in either complete run.

| Product | Logical Dice | Structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| Juice bottles | 86.894% | 85.089% | 86.679% | 0/94 |
| Breakfast boxes | 83.958% | 44.654% | 73.537% | 57/90 |
| Screw bags | 90.223% | 2.345% | 81.746% | 61/82 |
| Pushpins | 91.629% | 16.760% | 89.946% | 67/81 |
| Splicing connectors | 93.980% | 14.898% | 89.870% | 76/85 |
| Pooled | 89.368% | 37.744% | 82.694% | 261/432 |

There were 23 logical misses and 12 healthy alarms. Average per-photo Dice was 79.781% for logical defects, 21.970% for structural defects and 54.630% across all defective photos. Juice bottles alone reached the structural threshold in this run. The 10.684 percentage point difference in bottle structural Dice between training starts warrants further investigation.

Both complete passes reproduced the preceding pooled logical scores. The same training call selected a representation for each product without category names. The selection sequence and many of the intermediate checks are still hand designed. This work has yet to demonstrate fully learned reasoning or independent generalization.
