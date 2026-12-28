# Finding rough plastic next to a tear

The [previous detector](SITE_TINTED.md) often outlined the dark opening and stopped before the damaged plastic around it. The first 16 damaged bags accounted for 10,801 of 47,535 incorrectly included or excluded pixels on damaged bags in seed 42 and 10,416 of 45,888 in seed 7. These counts exclude healthy alarms. This made the group a useful place to investigate.

## Learning the texture of a disturbed surface

We sampled 1,024 small crops from every fourth healthy training image. We left a quarter untouched. On the others we added a winding strip of uneven brightness and fine detail at several scales. The known strip supplied a pixel target. The network sees brightness, local changes in brightness along the two main directions and the amount of fine texture in two neighborhood sizes. It learns to distinguish a disturbed strip from ordinary folds, reflections and metal edges.

At inspection we use the earlier enclosure model and its estimate of typical component radius. We require an existing mask smaller than 100 squared radii with at least 55% of its pixels darker than 18 on the 0–255 scale. The mask must contain a disk of roughly half a radius. This excludes thin warnings along healthy seams.

We keep scores above 0.7 within five radii of the mask, close small gaps and require a connected patch with at least five pixels within four pixels of the mask. Lower score thresholds sometimes followed a nearby screw. A second step closes gaps with an elliptical kernel about 1.5 radii across, accepting changes only near newly detected texture. These rules, the synthetic disturbance and the network inputs were designed manually. Inspection of benchmark errors informed development. The network trained only on healthy photos and synthetic edits.

## Replay on 341 bags

Each pair lists seeds 42 and 7. Pooled scores include healthy alarms.

| Step | Structural Dice (%) | Mean per damaged bag (%) | Misses out of 82 |
|---|---:|---:|---:|
| Previous | 83.11 / 83.80 | 78.30 / 79.13 | 2 / 1 |
| Add connected rough texture | 84.14 / 84.73 | 79.27 / 80.05 | 2 / 1 |
| Close nearby gaps | **84.31 / 84.93** | **79.41 / 80.23** | 2 / 1 |

The final step relative to the previous detector recovered 4,414 and 4,057 marked pixels and added 1,953 and 1,646 incorrect pixels. Dice improved on 11 of 13 changed images in seed 42 and 9 of 12 in seed 7. On bag 004 it rose from 45.27% and 48.56% to 81.23% and 85.05%. Some extra pixels still fell outside the annotation on 006 and 012, reducing Dice in both runs. Bag 015 also regressed slightly in seed 7. All healthy and logical predictions stayed identical.

## Verification

Repeating the fit reproduced the weights and both masks pixel for pixel on each of 341 bags in both runs. The comparison used cached upstream predictions and models, carrying forward the other four products' counts. The separate fresh run through the shortfall stage predates this experiment. Both runs still fall short of the 85% structural target. Independent evaluation on unseen photos remains necessary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --crease
python -m unittest tests.test_site_crease
```

Compare `tinted_partial`, `crease_texture` and `crease_bridge`.
