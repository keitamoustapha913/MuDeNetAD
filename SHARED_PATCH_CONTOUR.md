# Can the same anomaly scores produce better outlines?

The [separate predictions experiment](SHARED_PATCH_HEADS.md) often placed its strongest signal on physical damage but lost the defect before displaying an outline. We kept the stronger of its two scores at every cell and varied the alarm and outline independently. Every method sees the same 24 by 24 grid. Real defect labels enter only the evaluation.

## Two ways to decide whether to inspect a photo

* **Peak** uses the strongest cell, as before.
* **Mass** averages the logarithms of the 16 strongest scores. Moderate evidence spread across several cells can outweigh an isolated extreme value. These cells can be anywhere in the photo.

Both use the [same rank rule](SHARED_TALLY_GATE.md) on unedited healthy validation photos to set their own alarm limit. Each rule is used unchanged across all five products. A 5% calibration target does not guarantee the same false alarm rate on test images.

## Three ways to draw the outline

* **Fixed** highlights cells above one quarter of the healthy peak limit. This cutoff stays fixed across photos, including when using the mass alarm.
* **Relative** highlights cells above one quarter of the current photo's peak.
* **Learned** trains a small neural network on the [same two types of simulated edits](SHARED_PATCH_HEADS.md#what-changes-during-training). The outline network gets 384 edited examples from the next 64 healthy training photos, separate from the first 64 that supplied edits for the defect classifier. Both sets were available to the earlier healthy representation models. No validation edits are used to learn outlines.

The [outline network](normal_parts/shared_patch_contour.py) sees the logarithm of each score, its difference from the photo's peak and median in log space, and the local average log score over three-by-three and seven-by-seven neighborhoods. It minimizes one minus mean soft Dice against the generated masks. A cell is retained above a sigmoid output of 0.5. We also keep every maximum as a safeguard. Thus the learned method combines neural prediction and a peak rule. It cannot resolve boundaries inside a grid cell.

A photo must pass its alarm before the outline is displayed. The fixed outline can be empty even after a mass alarm. Reported healthy alarms count nonempty final masks.

## Results across all five products

Pairs show seeds 42 and 7. A touch needs one correctly highlighted pixel. The new network is an experiment and the main inspector remains unchanged.

| Alarm and outline | Logical touches of 561 | Physical touches of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Peak, fixed | 198 / 192 | 116 / 118 | 49 / 46 |
| Peak, relative | 192 / 189 | 96 / 103 | 49 / 46 |
| Peak, learned | 198 / 193 | 107 / 113 | 49 / 46 |
| Mass, fixed | 181 / 184 | 108 / 102 | 38 / 46 |
| Mass, relative | 177 / 182 | 93 / 91 | 39 / 46 |
| Mass, learned | 182 / 185 | 103 / 101 | 39 / 46 |

| Structural Dice | Peak, fixed | Peak, learned | Mass, learned |
|---|---:|---:|---:|
| Juice bottle | 51.12 / 55.42% | 53.45 / 53.92% | 53.21 / 51.88% |
| Breakfast box | 4.01 / 4.01% | 10.03 / 11.53% | 17.43 / 20.05% |
| Screw bag | 11.93 / 10.93% | 10.96 / 10.38% | 9.79 / 8.81% |
| Pushpins | 1.26 / 1.42% | 1.79 / 1.79% | 1.61 / 1.60% |
| Splicing connectors | 13.68 / 21.07% | 15.27 / 22.52% | 18.98 / 18.90% |

On breakfast boxes the learned outline alone improved coverage on 11 damaged photos in each run, as measured by pooled Dice. The mass alarm with that outline reached 14 / 15 of 90. Its gains did not carry over to screw bags, and the original peak and fixed combination retained the most physical touches overall.

## Reproduction

The [evaluation](normal_parts/shared_patch_contour_report.py) checks the original peak and fixed outline results against the previous study. The [saved report](shared_patch_contour_results.txt) uses the [same audit columns](SHARED_WITNESS_AUDIT.md#reproduction). Rank rows give logical and physical touches under the [common allowance](SHARED_TALLY_GATE.md#separating-ranking-quality-from-threshold-choice) for evaluation only. The test benchmark guided development. Both seeds evaluate the same photos.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_patch_contour_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_contour_results.txt -
```

## What is the best possible result with whole grid cells?

The [resolution audit](normal_parts/shared_grid_bound.py) uses the annotations only to measure a mathematical upper bound. It gives the hypothetical inspector full knowledge of the defects and zero alarms on healthy products. It applies the same nearest-neighbor grid expansion at the evaluation resolution as the patch experiments. For each cell it counts the pixels inside the defect and the total pixels. At Dice D on the zero-to-one scale, adding a cell improves the ratio exactly when its defective fraction exceeds D/2. Removing a cell with a fraction below D/2 also improves the ratio. An optimal selection therefore occurs among prefixes sorted by decreasing defective fraction. We check all such prefixes.

| Maximum pooled structural Dice | 24 × 24 | 48 × 48 | 96 × 96 | 192 × 192 |
|---|---:|---:|---:|---:|
| Juice bottle | 87.48% | 93.29% | 96.48% | 98.15% |
| Breakfast box | 93.25% | 96.26% | 98.09% | 99.06% |
| Screw bag | 72.16% | 84.77% | 92.02% | 95.97% |
| Pushpins | 53.50% | 71.45% | 84.13% | 92.02% |
| Splicing connectors | 84.91% | 91.54% | 95.67% | 97.92% |

The 24 by 24 output makes the 85% structural target impossible for three categories. Even at 96 by 96 the pushpin ceiling is below target. Of the four sizes tested, only 192 by 192 clears the structural target everywhere in principle. A finer decoder could use the existing coarse context alongside high-resolution image details. Most scores are well below their limits, so finer resolution alone cannot solve the problem.

The [complete bounds](shared_grid_bound_results.txt) give product, grid side, category, number of defective photos, maximum pooled Dice, mean individually optimized Dice and number of photos with maximum Dice below 50%. The pooled and individual optimizations are separate. These limits apply only to this output representation.

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_grid_bound \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_grid_bound_results.txt -
```
