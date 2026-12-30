# Finding exposed background inside a moving enclosure

The [registered parts replay](SITE_REGISTERED_PARTS.md) missed every annotated pixel on 56 / 59 of 82 damaged screw bags. The interior of a tear often looks like the dark table around the product. An inventory check can count every component correctly and still miss this damage.

## Learning and controls

We revisited the [earlier exterior classifier](SITE_EXTERIOR.md) on the current inventory route. The [new review](normal_parts/site_exterior_patch.py) separates finding a suspicious patch from tracing its outline. Only collections that pass the existing inventory checks qualify. In these five collections that was screw bags.

1. Estimate a rotated enclosure from the largest foreground contour in each healthy training photo. Sample 200 locations well inside and 200 outside per usable view. A small network learns to distinguish the two from brightness, color differences and texture. The labels come from the fitted frame.
2. On each of 60 healthy validation images, find the darkest 9 × 9 patch after masking out the boundary band. Require stronger evidence than the largest healthy response before replacing a prediction. A trial using only the thickness of the network prediction confused some dark reflections with openings.
3. Compare two outlines around those same peaks. One uses the brightness cutoff directly. The other follows connected areas classified as exterior. Both remove thin bridges to the outer edge, select regions touching the suspicious patches and expand them by five pixels. An absent region preserves the previous prediction.

The detector assumes a dark background and a roughly rectangular enclosure. The margins, patch sizes and expansion are engineered. Test feedback informed development. The network improves outlines modestly. The patch check accounts for most of the gain.

## Results on 341 bags

Pairs give seeds 42 and 7. A hit means at least one correctly highlighted pixel.

| Review | Structural Dice (%) | Mean Dice per damaged photo (%) | Hits out of 82 | Combined Dice (%) |
|---|---:|---:|---:|---:|
| Incoming | 9.735 / 10.520 | 11.453 / 8.844 | 26 / 23 | 90.919 / 87.153 |
| Brightness alone | 17.583 / 17.324 | 23.263 / 20.654 | 38 / 35 | 91.257 / 87.401 |
| Learned outline | 18.222 / 17.809 | 24.009 / 21.306 | 38 / 35 | 91.266 / 87.410 |

Both runs changed 13 damaged photos, recovering 12 complete misses. Logical Dice stayed at 93.742 / 89.839% and healthy alarms stayed at 6 / 5 of 122. The previous whole-region warnings on damaged photos 074 / 056 still cover 133,930 / 132,896 pixels for defects of only 471 / 527 pixels. These warnings and damage to the contents remain open problems.

## Reproduction

Run in the vision environment. The columns follow the table above.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.site_inventory_route --exposure-review \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{splicing_connectors,pushpins}
```

The replay refitted the new stage from the image directories and compared predicted area, reference area and intersection for every bag with the prototype. The incoming counts and unaffected collections came from the previous evaluation. This is a retrospective comparison on the same benchmark.
