# Do the combined reviews reproduce the five-product replay?

The [mixed vote](SURFACE_TRANSFER.md) initially used a recount from saved summaries for all stages before the surface check. Here we separately refit the inventory, outline, conflict and surface reviews and apply them to the [archived inspector masks](PAIRED_LIVE.md) on all five products. The upstream inspector remains fixed at seed 42. Every collection uses the same procedure with the same four seeds for surface discovery. The outline model sees training examples from all five collections. The experiment evaluates the complete sequence of reviews on familiar products.

## How to inspect a new photo

Fit the [review](surface_joint.py) once per collection. Supply the five paths in benchmark order and the path of the collection providing healthy examples. The initial mask can come from the upstream inspector on a new photograph.

```python
from surface_joint import SurfaceJoint

review = SurfaceJoint.fit(roots, root)
mask = review.predict(image, inspector.predict(image))
```

The inventory and boundary review runs first. The context check can replace a conflicting warning. A photo with an empty prediction receives a surface review only if at least two surface fits qualify. The procedure requires two seeds to agree on each new pixel. No category name enters the decision. There are still hand-designed assumptions about component shape, training perturbations and which evidence to accept.

## What the checks prove

The [runner](surface_joint_check.py) checks the source archive against every photograph's recorded annotation size, overlap and prediction size, then measures new masks at the annotation resolution. The [report](surface_joint_report.py) verifies the pre-surface totals separately for each product and defect type. It compares final pooled and per-photo Dice, precision, recall and IoU computed from pixel counts against an independent histogram calculation. It also checks pooled results, mean Dice, complete misses, healthy alarms and target counts against the [previous replay](surface_transfer_joint.py). Agreement on counts cannot establish pixel-wise identity between two different masks.

Each product file contains its name, source seed, photograph count, qualifying surface seeds, changed pre-surface counts, additions on empty photos and the histogram metrics. Each count triple gives annotated, correctly marked and predicted pixels. The image and pixel AUROC, pixel average precision and AUPRO up to 30% false-positive rate in the histogram summaries use binary outputs encoded as zero and 255. Those curves contain only one nontrivial operating point. They cannot establish the ranking quality of a continuous anomaly heat map.

## Results on 1,568 photos

Only breakfast boxes met the moving-surface criteria. All four seeds qualified there. No other category produced a usable ensemble. Applying one procedure to all five collections therefore gives evidence of selective activation, with no demonstrated benefit from this module on the other four products.

The direct evaluation reproduced the initial mixed vote's aggregate results. The added warnings were breakfast boxes 066 and 069. The first covered 997 of 1,301 annotated pixels with 1,021 predicted pixels. The second covered 1,022 of 1,191 with 1,107 predicted. The initial masks for both were empty.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Physical misses |
|---|---:|---:|---:|---:|---:|
| Juice bottles | 88.59% | 87.13% | 88.40% | 78.80% | 2/94 |
| Breakfast boxes | 92.81% | 89.51% | 92.00% | 69.26% | 5/90 |
| Screw bags | 96.13% | 85.23% | 95.91% | 75.85% | 4/82 |
| Pushpins | 94.43% | 85.19% | 94.28% | 80.66% | 0/81 |
| Splicing connectors | 95.86% | 89.42% | 95.51% | 73.46% | 4/85 |
| **All products** | **94.05%** | **88.70%** | **93.51%** | **75.55%** | **15/432** |

All 15 pooled targets passed. All 561 logical cases had some overlap, although one screw bag scored below 50% Dice. All 575 healthy masks stayed clear. For all defects pooled together, precision was 93.53%, recall was 93.50% and intersection over union was 87.82%. This is a retrospective benchmark with engineered rules. The starting masks and photographs are shared with previous comparisons.

## Where the error comes from

The report groups photos into complete misses, nonzero Dice below 50% and Dice of at least 50%. The 50% cutoff is descriptive. Each tuple gives the number of cases, the sum of extra and missed pixels and the loss in mean Dice percentage points relative to perfect masks across the category. A case with Dice 0.4 contributes 0.6 divided by the number of damaged cases to the mean loss.

Across 432 physically damaged photos, 15 were completely missed, 28 had positive Dice below 50% and 389 reached at least 50%. Perfect recovery of the misses alone would raise the overall mean structural Dice from 75.55% to only 79.02%.

Breakfast boxes had 11 partial detections below 50% Dice. These accounted for 94,784 wrong pixels, compared with 3,477 on the five complete misses. In particular, photo 024 covered 24,427 of 28,275 annotated pixels but included 54,045 extra pixels. Photo 070 had only 131 extra pixels while omitting 8,303. These opposite errors motivate a comparison of how the model groups material inside a component, since simply changing every outline in one direction would risk worsening other cases.

## Reproduction

Use the [five archives](BOUNDARY_JOINT.md) with the vision environment active. Each process refits its own copy of the shared boundary model from the same five training collections. The first part of the report prints pooled Dice, mean Dice, precision, recall, IoU, overlap count and healthy alarms in that order. The second prints the three error groups described above.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m surface_joint_check "$i" "${roots[@]}" | cmp - "surface_joint_$i.txt" || exit 1
done
python -B -m surface_joint_report "${roots[1]}"
python -B -m unittest tests.test_surface_joint tests.test_surface_transfer_vote tests.test_surface_transfer tests.test_surface_peers tests.test_joint_inspector tests.test_joint_conflict tests.test_boundary_joint_report tests.test_boundary_joint tests.test_curved_consensus tests.test_context_disagreement
```
