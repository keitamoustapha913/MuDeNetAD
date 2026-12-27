# Finding a missing ingredient in a full compartment

A compartment can look full even when one of its usual ingredients is missing. In the last three missed breakfast boxes per run, the material classifier still recognized food in the expected place. Its area alone gave no warning.

## What the detector learns

The existing neural classifier estimates which pixels belong to each recurring material within a compartment. Those boundaries can move from one photo to the next. For each material in a subdivided compartment, the new check groups local colour, saturation and texture measurements from good training photos into eight clusters. A small network learns to predict these cluster assignments. The groups describe visual patterns and may represent different views of the same ingredient.

For each pattern we sum the network probabilities over the material and record the smallest total seen across normal training and validation photos. A total below half that minimum after adding one to both counts indicates a shortage. We highlight the affected material in the current photo only when earlier stages produced no warning. The number of groups and the half-minimum threshold are design choices. The method cannot outline an entirely absent material if no corresponding pixels remain.

Only breakfast boxes qualified through the earlier learned subdivision stage. Training used 351 good boxes and calibration also used 62 good validation boxes. No ingredient names, compartment coordinates or defective examples enter fitting.

## What changed

| Check | Complete logical misses on 83 boxes, A / B | Mean logical Dice, A / B |
|---|---:|---:|
| Previous detector | 3 / 3 | 82.55% / 82.47% |
| Total material area | 3 / 3 | 82.55% / 82.47% |
| Nearest cluster counts | 0 / 0 | 85.83% / 85.64% |
| Neural probability totals | 0 / 0 | 85.83% / 85.64% |

The two mixture checks changed exactly the same predictions. This comparison supports measuring the mix of appearances. It gives no evidence that the extra classifier improves over direct clustering. A fresh seed 42 fit reproduced the compressed per-photo counts byte for byte. Both runs left all physical predictions and good photos unchanged. Test failures informed the design, so the results need blind validation.

## Reproduce

From the repository root with the vision environment active, run the following commands. The first two refit the hierarchy and evaluate all 275 box photos. The remaining products retain their prior counts. The last two commands can also replay the committed counts without training.

```sh
python -m normal_parts.blend_check .artifacts/cross/breakfast_box /tmp/blend 42
python -m normal_parts.blend_check .artifacts/cross/breakfast_box /tmp/blend 7
python -m normal_parts.blend_results /tmp/blend
python -m normal_parts.blend_results
python -m normal_parts.five_product_audit
```
