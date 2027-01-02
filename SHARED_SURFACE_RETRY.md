# When the first warning hides a better outline

Breakfast boxes had the most missed physical defects in the [previous evaluation](SHARED_TILE_REVIEW.md). On two damaged boxes in run 7, a rough warning prevented the fine checks from running. The review then rejected that warning, leaving an empty prediction. On other boxes the rough warning stayed and covered too much food.

The revised inspector reuses two checks trained from healthy photos. When the reviewed prediction is empty, it combines the loose material and surface predictions. When a prediction remains, it only replaces it if two comparisons each exceed 50% Dice. First, the color and brightness check must agree with the neural check. Second, their combined outline must agree with the existing prediction. The cutoff is a hand-chosen rule. The checks use no product name or preset coordinates. Only breakfast boxes qualified for both models.

## What changed on the 90 damaged boxes?

| Method | Mean physical Dice per photo, 42 / 7 | Physical hits, 42 / 7 | Pooled logical Dice, 42 / 7 |
|---|---:|---:|---:|
| Previous | 67.391 / 63.426% | 81 / 77 | 88.813 / 87.362% |
| Retry empty predictions | 67.391 / 64.819% | 81 / 79 | 88.813 / 87.362% |
| Also replace on overlap alone | 69.298 / 66.367% | 81 / 79 | 80.274 / 78.529% |
| Require both comparisons | **69.075 / 66.027%** | **81 / 79** | **88.813 / 87.362%** |

Overlap alone sometimes replaced a large logical warning with a small part of it. Requiring both comparisons preserved all logical and healthy predictions. Seven physical outlines improved in each run. Some tighter outlines lost correct pixels while removing far more incorrect ones. On box 020 in run 42 the inspector lost nine correct pixels and removed 1,469 incorrect ones.

In run 7, box 033 went from a miss to 675 correct pixels out of 705 highlighted, with 787 damaged pixels. Box 065 had 533 correct pixels out of 2,312 highlighted, with 746 damaged pixels. That second outline is still too large. Retrying alone slightly lowered pooled structural Dice in this run. With both comparisons, pooled structural Dice improved from 88.853 / 88.774% to 89.016 / 88.884%.

## Verification

The [first](shared_surface_retry_42.txt) and [second](shared_surface_retry_7.txt) reports use freshly fitted fine checks on saved predictions. An independent replay using saved detector outputs and intersection over union reproduced all 550 breakfast box masks and the comparison scores. Other products retain the earlier scores. The two runs share test photos, and inspecting benchmark errors guided the design. These results do not establish blind generalization.

The report columns give seed, product, comparison, pooled logical Dice, logical hits, pooled physical Dice, physical hits, pooled combined Dice and healthy alarms. Recomputed rows also give mean physical Dice, physical warnings with no correct pixels and mean logical Dice. To regenerate the preceding predictions as well, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_surface_retry_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_surface_retry_${seed}.txt" -
done
```
