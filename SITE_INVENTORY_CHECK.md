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
