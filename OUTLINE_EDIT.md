# Do matching warnings have better outlines?

The [matching network](OUTLINE_CORRESPONDENCE.md) learned to recognize perturbed regions from other products. The real breakfast replay had only nine proposals per group. To test its usefulness more broadly, we produced independent patch warnings on all five products.

## Comparison

We started from the [paired inspector](PAIRED_LIVE.md) seed 42 archives for all 1,568 photographs, before later reviews. This is a different starting point from the breakfast replay. The [runner](outline_edit_check.py) checks every original pixel count against the paired results and generates proposals before reading the corresponding annotation. The same procedure runs on every product.

A PatchContext network trains on the target's healthy images and artificial disturbances. We subtract the 99th percentile of healthy validation scores at each position and interpolate the result to the original mask grid. Of the connected positive regions, the one sharing most pixels with the original warning becomes the alternative. An empty warning remains empty.

The matcher learns from normal crops of the other four products. Its task is to recognize whether outlines refer to the same region. It receives only two shared-area fractions. Real test labels never enter its training. Seeds 42 and 7 change the training examples and initial weights for the new networks while keeping the original masks fixed.

## Whole-mask replacement

| Policy | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Targets passed |
|---|---:|---:|---:|---:|---:|
| Original | 92.782 | 88.579 | 92.364 | 74.923 | 15 |
| Replace every proposal | 17.555 / 17.461 | 17.635 / 18.645 | 17.563 / 17.583 | 34.998 / 36.246 | 0 / 0 |
| Require 75% of smaller area | 29.162 / 26.035 | 23.048 / 24.046 | 28.544 / 25.830 | 45.943 / 45.006 | 0 / 0 |
| Require learned match | 90.064 / 89.856 | 84.923 / 85.724 | 89.550 / 89.441 | 64.229 / 65.362 | 10 / 10 |
| Intersection after match | 90.100 / 90.008 | 85.797 / 86.614 | 89.676 / 89.670 | 66.650 / 67.607 | 10 / 10 |
| Union after match | 92.739 / 92.622 | 87.691 / 87.684 | 92.231 / 92.126 | 72.046 / 72.328 | 12 / 12 |

Of 897 and 899 alternative masks, the matcher accepted 308 and 303. Replacement improved 30 and 29 photos and harmed 278 and 274. The spatial context network often flags only a small portion of the original warning. A small region fully inside a much larger one passes the fixed containment rule. Even a correctly matched region can have a worse boundary.

## Checking individual pixels

A [boundary model](BOUNDARY_AFFINITY.md) learns pixel membership from simulated shape changes on healthy crops of the other four products. It examines the narrow band around the original outline. In the strict version it changes membership only above 95% confidence for the new class. The ordinary version uses 50%. The vote requires the independent patch mask to agree on the new pixel value. The final variant also requires a learned match before any edit. These comparisons reuse the exact same initial predictions. The runner refits the patch network and matcher and verifies all their saved proposal counts and match decisions on the second pass.

| Policy | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Targets passed |
|---|---:|---:|---:|---:|---:|
| Boundary alone, 50% | 93.184 / 93.251 | 88.817 / 88.794 | 92.750 / 92.808 | 73.862 / 73.674 | 13 / 13 |
| Boundary alone, strict | 93.031 / 93.092 | 88.766 / 88.763 | 92.606 / 92.661 | 74.864 / 74.872 | 15 / 15 |
| Strict with pixel agreement | 93.018 / 93.073 | 88.678 / 88.663 | 92.586 / 92.634 | 74.953 / 74.952 | 15 / 15 |
| Strict with pixel agreement and matching | 92.809 / 92.794 | 88.615 / 88.600 | 92.392 / 92.377 | 74.990 / 74.972 | 15 / 15 |

The [conservative review](outline_edit.py) with matching improved 93 and 73 physical cases and reduced Dice on 34 and 28. Removing the matching step improved pooled scores but increased physical declines to 75 and 66. Even with matching, mean structural Dice fell for pushpins in both fits. Its pooled structural Dice stayed narrowly above target at 85.149% and 85.156%. Empty warnings remain unchanged.

This is evidence that pixel membership can transfer and that matching alone is insufficient for deciding which outline to trust. The changes in average per-photo performance are small. The upstream inspector and patch scorer use healthy examples of each target. This retrospective experiment does not demonstrate generalization of the entire detector and does not change the default inspector.

## Reproduction

Run in the vision environment with the existing paired archives. Whole-mask files store proposal hits and area, intersection hits and area, then the match flag. Boundary files store changes in hits and predicted area for strict, ordinary, strict vote and ordinary vote. Zero count changes are omitted. Counts cannot distinguish different masks with identical area and hit counts.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    for i in 0 1 2 3 4
    do
        python -B -m outline_edit_check "$i" "$seed" "${roots[@]}" | cmp - "outline_edit_${seed}_$i.txt" || exit 1
        python -B -m outline_edit_check "$i" "$seed" "${roots[@]}" --boundary | cmp - "outline_edit_edge_${seed}_$i.txt" || exit 1
    done
done
python -B -m outline_edit_report
python -B -m outline_edit_edge
python -B -m unittest tests.test_outline_edit
```
