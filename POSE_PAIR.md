# Can the detector recognize two short parts when one touches another object?

The [count check](POSE_SHORTFALL.md) recovered missing screws. Bags 036 and 038 still had two visible screws, so their count looked normal. Both contained two short screws. A nearby round component made one end look like a continuation of the shaft. Each pose classifier assigned one short and one long label on both photos.

An exploratory comparison trained a classifier on aligned normal ends with compact objects pasted beside short parts. We took the weaker of the two short-part scores and compared it with the healthy maximum. Both missed pairs fell below that threshold in both runs. The largest healthy scores were 7.99 / 8.71, compared with 1.48 / −0.89 on 036 and 5.42 / 8.55 on 038. A shifted crop could make a healthy long part appear short. This prompted the search for an uninterrupted long axis before deciding where to draw the outline. The tracked implementation and replay below cover the resulting axis method.

## Separating the decision from the outline

The [pair check](normal_parts/pose_pair.py) reuses the same learned length classes and pose candidates. Only screw bags met the earlier discovery requirements. The two typical lengths were 113.55 and 165.29 pixels on the resized images.

1. For each of the two highest-ranked separate poses, search nearby angles and offsets for a line spanning the longer length. Sample 60 points along its interior and smooth over five neighbors. Score each line by its weakest stretch. Keep the highest score across both candidates.
2. Estimate the lowest healthy score from 120 normal training photos and 60 validation photos for each network. If either candidate can explain the longer length, keep the earlier prediction. Require two available poses and a score below the healthy floor in both models. A previous nonempty mask always takes priority.
3. For each candidate, align the common section against the average of both length templates. Search both directions. The fitting window ends around the short tip so the disputed extension has little influence on alignment.
4. Keep the best alignment in each direction and ask a [neural classifier](normal_parts/endpoint_direction.py) which one starts at the wider end. Stable outlines in healthy photos supply the training examples. Brightness near the sides of each end supplies provisional labels.
5. Highlight the difference between the two learned lengths for both candidates. Either short part could be the one that needs replacing.

The continuity score assumes that a complete long part contains an uninterrupted bright strip. That assumption, the sampling grid and the projection of two possible extensions are engineered. A smaller part than either learned size can produce a poor outline.

## Does the trained direction classifier help?

Pairs show the two outline seeds 42 and 7. Both models must flag the same photo. The earlier stage had already located 096 at seed 7, so we kept that prediction.

| Logical bag | Strongest long line | Dice using template direction (%) | Dice with learned direction (%) |
|---|---:|---:|---:|
| 036 | 85.6 / 80.2 | 47.39 / 42.00 | 89.30 / 83.34 |
| 038 | 78.4 / 78.4 | 90.32 / 87.78 | 90.32 / 87.78 |
| 096 | 92.0 / 92.0 | 36.03 / unchanged | 36.03 / unchanged |

The healthy reference minima were 131.0 / 126.6. Among healthy test photos with two candidates, the minima were 139.4 / 132.8. Both models found an apparent break in seven physically damaged bags as well. Preserving earlier predictions prevented those warnings from replacing the corresponding physical damage masks. The single-network control gave the same supplemental counts in this experiment.

The learned direction improved one photo per run. It did not increase the number of alarms. On 096 at seed 42 the detector highlighted 2,632 pixels and overlapped 872 of the 2,209 annotated pixels. The assumption of two standard short parts fit this case poorly.

## Five-product replay

| Measurement | Before | With pair check |
|---|---:|---:|
| Logical bags with any correct overlap out of 137 | 132 / 132 | 135 / 134 |
| Mean logical Dice per bag (%) | 84.35 / 82.77 | 85.93 / 84.02 |
| Pooled logical Dice on bags (%) | 91.82 / 90.69 | 91.85 / 90.72 |
| Logical photos located out of 561 | 553 / 552 | 556 / 554 |
| Mean logical Dice per photo (%) | 85.27 / 84.93 | 85.65 / 85.24 |
| Pooled logical Dice (%) | 91.72 / 91.26 | 91.73 / 91.27 |
| Pooled structural Dice (%) | 87.16 / 87.19 | 87.16 / 87.19 |
| Pooled combined Dice (%) | 91.28 / 90.87 | 91.29 / 90.88 |

All 15 pooled thresholds passed, with no alarms on 575 healthy products. The check alone touched 37 logical bags and three damaged bags. The results above include earlier checks. The two outline choices share an alarm decision. We examined test failures while choosing the alignment and scoring methods. This retrospective comparison does not establish performance on a new product.

## Reproduction

The live function `normal_parts.pose_pair.inspector(root, seed)` accepts a healthy reference root and an outline seed. Its returned function accepts an image and the previous Boolean mask. A fresh fit from disk reproduced the pose pair archive byte for byte. The [archive](normal_parts_pose_pair_results.json) records normal scores, all test scores with two available candidates, and both outline counts where a network raised an alarm. The [recount](normal_parts/pose_pair_results.py) verifies the decisions against the normal minima and replays earlier saved counts.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.pose_pair "${roots[@]}" | cmp - normal_parts_pose_pair_results.json
python -B -m normal_parts.pose_pair_results "${roots[@]}"
python -B -m unittest tests.test_pose_pair tests.test_pose_shortfall tests.test_pose_inventory tests.test_edge_embedding tests.test_edge_reference
```
