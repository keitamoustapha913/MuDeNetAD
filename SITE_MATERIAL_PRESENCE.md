# Which materials must appear together?

After the [shared transition check](SITE_TRANSITION.md), three and five breakfast boxes with logical errors still had empty predictions. In these photos the compartment normally containing banana slices and nuts appeared to contain only slices. Individual patches could look familiar even when a whole ingredient was missing. Clustering eight patch types by color and texture produced overlapping counts on normal and defective boxes.

## Learning a regional expectation

The [material presence check](normal_parts/site_material_presence.py) runs the same procedure separately on all five collections. The existing [material network](normal_parts/site_material_codes.py) learns to assign similar codes to patches from the same location in different normal photographs. It trains on every sixth healthy training image. Connected regions in its average predictions supply the candidate compartments. The algorithm receives no product names, ingredient labels or coordinates. Regions without a reliable interior can be absent, as happened on pushpins in both runs.

Within each region we measure hue after smoothing over seven pixels and sampling every fourth pixel. Hue is circular, so we place the break opposite the region's average training hue. At every possible cut in this ordering, measure the fraction of samples on each side. Store the smallest fraction seen on any healthy training or validation photograph. A color range is required only if this minimum is at least 2%. A new fraction below half this minimum triggers review. This measures a shortage of a recurring color range. It does not identify ingredients by name or distinguish materials with identical colors.

Only empty predictions qualify. The fixed control highlights the average discovered region. The adaptive method uses the neural material prediction for the current photograph, allowing the boundary to move up to three feature cells from the average region. This margin approximately matches the radius of the network's wider texture patch.

## Results

Pairs show seeds 42 and 7. We reused the preceding predictions and fitted the new material check from disk on all five products.

| Breakfast box method | Logical Dice (%) | Mean logical Dice per photo (%) | Combined Dice (%) | Complete logical misses |
|---|---:|---:|---:|---:|
| Incoming | 86.134 / 84.202 | 80.351 / 77.160 | 86.155 / 84.452 | 3 / 5 |
| Fixed region | 87.464 / 86.363 | 83.668 / 82.544 | 87.173 / 86.104 | 0 / 0 |
| Adaptive outline | 87.555 / 86.508 | 83.785 / 82.727 | 87.243 / 86.216 | 0 / 0 |

Both runs recovered 005, 006 and 012. The second also recovered 007 and 008, which already had warnings in the first. Individual Dice on the new predictions ranged from 91.40% to 96.28%. No other prediction changed. All 83 logical breakfast box cases now have overlap in both runs. Repeating the breakfast box fit from disk reproduced the per-photo counts.

As a control we applied the same hue test to the full photograph without region discovery. It flagged none of the 275 breakfast boxes and would have added warnings on three healthy pushpin trays with blank incoming predictions. This comparison supports learning where to check for a material. The adaptive outline gave a smaller additional gain.

Across all five products, pooled logical Dice rose from 91.848 / 91.427% to 92.138 / 91.888%. Complete logical misses fell from 7 / 9 to 4 / 4 of 561, all on screw bags. Healthy alarms remained 6 / 9 of 575 and structural results were unchanged. We verified test order, classes, annotated areas and overlap bounds for all three methods on 1,568 photographs per seed.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --material-presence
python -m unittest discover -s tests -p test_site_material_presence.py
```

The network learns the regions and their outlines. The hue representation, minimum coverage, shortage ratio and boundary margin are engineered. We compared several outline margins after inspecting benchmark failures. The same photographs are used in both runs. These are retrospective results.
