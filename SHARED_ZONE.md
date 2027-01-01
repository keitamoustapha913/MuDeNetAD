# Can the same neural task learn what belongs in each region?

Small defects account for many missed photos. In the first run, the median missed breakfast box defect covered 1,071 pixels, compared with 4,374.5 pixels for damage that had some overlap. Missing all 34 of those photos cost only 4.23% of the annotated damaged pixels. We therefore tracked individual photos alongside pooled Dice.

## A location prediction exercise

We used one training procedure with the same settings on each product. Each fit sees only that collection's healthy images. The network gets neither the product name nor the patch coordinates.

1. Measure brightness, color differences, texture and edge direction over three neighborhood sizes.
2. At each position, summarize which features recur across healthy photos. Cluster these summaries into eight groups. Eight is a chosen capacity, with no expectation of eight actual components.
3. Train a small neural network to predict the group from patch appearance alone. The cluster assignment at its original location gives the training label.
4. At inspection, score how unlikely the expected group is. Average nearby scores and outline the strongest connected region above 35% of the peak.
5. Keep existing warnings intact. For an empty prediction, require the peak to exceed the highest healthy validation peak and three times the highest training or validation score at that position.

The last condition addresses locations that are naturally difficult to predict. Without it, the two runs added 16 / 4 healthy alarms. In the first run alone, ten healthy pushpin warnings occurred at sites where healthy examples had produced similarly high scores. The multiplier is a retrospective engineering choice. We examined benchmark failures while developing it.

![Region assignments from normal training images](shared_zone_regions.png)

From left to right the panels show bottles, boxes, bags, pins and connectors. Colors order each fit's groups by average brightness. A shared color across products does not imply a shared component identity. The diagram shows learned location groups, not anomaly masks.

The model separated the two labels, food compartments, repeated pin positions and connector ends. On bags it largely grouped packaging regions. Parts that can move independently need more than a fixed location group.

## What changed on real defects?

| Method | Mean structural Dice across damaged photos | Healthy alarms | Targets passed |
|---|---:|---:|---:|
| Previous inspector | 66.19 / 65.40% | 9 / 15 | 15 / 15 |
| Learned groups without the location check | 66.50 / 65.71% | 25 / 19 | 12 / 12 |
| Fixed two-by-four grid with the location check | 66.21 / 65.64% | 9 / 16 | 15 / 14 |
| Learned groups with the location check | 66.50 / 65.67% | 9 / 15 | 15 / 15 |

Pairs give seeds 42 and 7. The grid control used the same network and inputs. It recovered a different subset of connector photos and did not recover any boxes. The shared neural task on its own with just the global check scored 22.55 / 22.71% combined pooled Dice, compared with 12.17 / 14.31% for the grid. It remains a supplement to a hybrid inspector.

Only two previously missed breakfast boxes changed under the selected rule. On 019, the model found 1,185 / 1,289 of 1,466 annotated pixels. On 062, it found 1,682 / 1,351 of 3,699. Box structural Dice increased from 87.57 / 86.78% to 87.66 / 86.84%. Giving each damaged box equal weight, mean Dice rose from 43.44 / 40.84% to 44.96 / 42.14%. There were still 32 / 35 complete misses among 90 damaged boxes. Logical results and healthy predictions were unchanged across all five products.

Raising the location multiplier from three to four retained both recoveries. Lowering it to two added a partially correct warning on 056 and a misplaced connector warning on 029 in the second run. The two recovered cases are too few to establish generalization.

## Reproduction

Fresh fits reproduced all original candidate counts and scores before the extra location check for both methods and seeds. The archived test counts cover all 1,568 photos per seed. The new stage ran on every image, including images where the previous inspector already had a prediction. Combining the results requires only the previous area because the new stage can act only on an empty mask. The full stack runner is also available for checking a product directly.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
  python -B -m normal_parts.shared_zone_check "$seed" "${roots[@]}" | cmp - <(xz -dc "shared_zone_${seed}.xz")
  python -B -m normal_parts.shared_zone_check --grid "$seed" "${roots[@]}" | cmp - <(xz -dc "shared_zone_grid_${seed}.xz")
done
python -B -m normal_parts.shared_zone_report
python -B -m normal_parts.shared_zone_maps "${roots[@]}"
python -B -m unittest tests.test_shared_zone
```
