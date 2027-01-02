# When does a color group help predict local material?

The [material experiment](SHARED_PATCH_MATERIAL.md) discovered three bottle groups and two connector groups from healthy colors. Switching from one reference per product to one per group helped locate logical bottle defects but lost every logical connector hit of the mixture network. We tested whether healthy photos reveal when to make that switch.

This standalone study uses the same five-product network weights for every reference choice within each seed. The first 192 sorted healthy training photos per collection define the appearance groups and normal fractions. The next 96 supply simulated material moves for training. Their unedited originals measure reference quality, separately from the 192 photos used to build the references. The validation photos set alarm limits. Real defect labels enter only the retrospective test evaluation. We chose the comparisons after inspecting benchmark errors.

## The decision from healthy photos

For each healthy photo, predict the fraction of each of the 16 learned appearances using either the whole product collection or the nearest color group. Sum the squared errors over appearances, locations and photos. The table shows the percentage reduction in error from using the color group. A negative value means the error increased. Window widths use the 160-pixel grid.

| Product | One position | 5 × 5 | 13 × 13 | 31 × 31 |
|---|---:|---:|---:|---:|
| Juice bottle | 8.19% | 32.83% | 51.31% | 60.14% |
| Splicing connectors | −0.13% | 4.21% | 13.81% | 26.58% |

The **consistent** rule uses the color group only if it reduces error at every scale. It selects the group for bottles and the full reference for connectors. Breakfast boxes, screw bags and pushpins did not have accepted variants. They retain their full references. This rule is hand-designed and was motivated by the observed scale differences. The choices use only healthy training images.

The **learned** comparison makes a softer decision separately at each location and scale. The fraction of squared error removed by the group sets its weight, with zero weight for ties or increases. We blend the two means and account for both within-reference variance and the gap between means. These are statistical weights applied to the neural network inputs.

## Does the finest-scale difference repeat?

The [stability audit](shared_patch_relevance_audit_results.txt) resamples the two errors for each photo together, 10,000 times with replacement. It reports the middle 95% of the resulting relative improvements. The references stay fixed. These ranges describe photo sampling variability and do not account for refitting the models or choosing the rule after examining the benchmark.

| Product and healthy split | Photos | Error reduction | Resampled range |
|---|---:|---:|---:|
| Bottle training check | 96 | 8.19% | 7.40 to 9.00% |
| Bottle validation | 54 | 8.88% | 7.87 to 9.90% |
| Connector training check | 96 | −0.13% | −0.23 to −0.03% |
| Connector validation | 60 | −0.18% | −0.35 to −0.02% |

## Separating the expected appearance from the allowed variation

The [evaluation](shared_patch_relevance_results.txt) reports the full reference as `mix`, the group reference as `context`, the group mean alone as `center` and the group standard deviation alone as `scale`. The latter includes the existing regularization for reference size. Each method calibrates its own maximum healthy score. This is a comparison of complete calibrated detectors. Both the features and the alarm threshold can change.

The `shared` rows use the earlier color network. The `plus_` rows combine the named mask with color by taking their union. Gains and losses compare each method with color. Peak alarms count logical photos above the limit, whether or not the outline touches the annotation. Hits require at least one correct pixel.

## What caused the lost warnings?

Pairs show seeds 42 and 7. These results use the material network alone.

| Reference | Logical bottle hits of 142 | Pooled logical bottle Dice | Logical connector hits of 108 | Pooled logical connector Dice | Healthy connector alarms of 119 |
|---|---:|---:|---:|---:|---:|
| Full | 60 / 60 | 36.206 / 36.786% | 4 / 5 | 16.196 / 19.167% | 2 / 3 |
| Group | 93 / 96 | 56.792 / 56.712% | 0 / 0 | 0 / 0% | 0 / 0 |
| Group mean only | 83 / 83 | 51.629 / 52.636% | 6 / 6 | 24.188 / 22.676% | 2 / 3 |
| Group spread only | 37 / 36 | 28.701 / 25.206% | 0 / 0 | 0 / 0% | 0 / 0 |
| Local learned weights | 87 / 87 | 53.918 / 54.497% | 4 / 3 | 15.324 / 12.068% | 0 / 1 |
| Consistent across scales | 93 / 96 | 56.792 / 56.712% | 4 / 5 | 16.196 / 19.167% | 2 / 3 |

**Changing the allowed variation alone was sufficient to lose all connector hits.** With group spread alone the largest response on any logical connector was 5.366 / 4.909, below the calibrated limits of 5.790 / 5.215. With both group statistics the second run raised one warning, but the mask missed the defect. Changing only the expected fractions helped both products. On bottles the full group reference worked better still. The spread estimate includes a larger variance floor for smaller samples. This comparison does not separate that floor from other differences in the estimated spread.

## Effect on the five-product experiment

The following totals combine each material prediction with the color network. The three collections without variants retain their previous predictions from the [material report](shared_patch_material_results.txt).

| Reference | Logical hits of 561 | Physical hits of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Full | 173 / 175 | 159 / 165 | 35 / 27 |
| Group wherever available | 176 / 178 | 160 / 165 | 33 / 24 |
| Group mean only | 175 / 175 | 160 / 167 | 35 / 27 |
| Local learned weights | 173 / 173 | 160 / 166 | 33 / 25 |
| Consistent across scales | 177 / 182 | 160 / 166 | 35 / 27 |

The consistency rule restores the full connector detector while keeping group-specific bottle predictions. It costs two and three healthy alarms relative to always using the group. In the combined connector detector, structural Dice falls from 38.265 / 37.753% to 29.307 / 30.010%. The softer weights offer another trade-off. They recover fewer logical connector hits but raise fewer healthy alarms. Neither method is ready to replace the main inspector.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_MMAP_THRESHOLD_=8388608
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for study in relevance relevance_audit; do
    .artifacts/vision/bin/python -B -m "normal_parts.shared_patch_${study}" "${roots[@]}" |
        diff -u "shared_patch_${study}_results.txt" -
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_relevance tests.test_shared_patch_material
```

The initial full-image evaluation and a replay from separately extracted healthy references and patch assignments produced identical reports. All 132 metric rows matched the expanded comparison. Its 24 additional consistency rows matched the reference selected before calibration. The 60 common baseline rows matched the preceding study, including hit counts, alarms and Dice.
