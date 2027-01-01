# Can two surface models recover a missing warning?

The [neighborhood test](SURFACE_NEIGHBORS.md) found points on six damaged surfaces. Healthy details outranked every correct point. Reviewing the [earlier moving surface study](SITE_MOVING_SURFACE.md) revealed a useful discrepancy. An optional curved mark model had outlined damage in box 069, but both current starting inspectors returned an empty mask there.

## Testing agreement instead of a fixed margin

We [refit the two models](curved_consensus.py) on normal examples. Each first learns two typical brightness levels at each location, finds a region where the appearance alternates and estimates the component scale. A convolutional network learns to trace simulated curved marks on the discovered components. Its alarm limit is the highest response on good training and validation crops. The previous optional method added a 10% margin after examining errors.

The new comparison uses each learned limit directly. When both predicted masks share at least one pixel we keep their union. We also evaluate their intersection and each individual prediction. The overlap condition is hand designed. No product names or supplied coordinates enter the decision.

## Inspection and reproduction

For a new image, fit [SurfaceInspector](surface_inspector.py) using the same fitted scene, roots and boundary model as the [joint inspector](JOINT_INSPECTOR.md).

```python
from surface_inspector import SurfaceInspector

model = SurfaceInspector.fit(scene, roots, root, seed, boundary=boundary)
mask = model.predict(image)
```

A nonempty joint prediction follows the [context review](JOINT_CONFLICT.md) in the last position. An empty prediction goes directly to surface agreement. The two paths are mutually exclusive. The benchmark comparison replays per-photo counts from those paths. It does not represent a new end-to-end retraining of the starting inspector.

Use the [ordered roots](LIVE_INVENTORY.md) and the raw joint comparison produced by the [order experiment](JOINT_CONFLICT.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m curved_consensus "${roots[1]}" "${roots[0]}" "${roots[@]:2}" | cmp - curved_consensus_results.txt
python -B -m curved_consensus_audit curved_consensus_results.txt .artifacts/five/joint-conflict.txt | cmp - curved_consensus_scores.txt
python -B -m unittest tests.test_curved_consensus tests.test_joint_inspector tests.test_context_disagreement tests.test_joint_conflict tests.test_surface_neighbors
```

## Results

The [surface fits](curved_consensus_results.txt) qualified only on breakfast boxes. Across the five products, 593 photographs had an empty prediction in at least one baseline. The 109 qualifying photos included 102 healthy boxes. A single fit at seed 7 raised a false alarm on healthy box 044. Seed 42 stayed clear there. Both found the same damage in box 069.

| Mask on box 069 | Correct pixels | Predicted pixels | Dice |
|---|---:|---:|---:|
| Seed 42 | 946 | 970 | 87.55% |
| Seed 7 | 895 | 961 | 83.18% |
| Intersection | 858 | 880 | 82.86% |
| Union after agreement | 983 | 1,051 | 87.69% |

The annotation contains 1,191 pixels. The two masks covered slightly different portions of the defect. Combining them recovered 37 extra correct pixels relative to seed 42, with 44 additional incorrect pixels. The joint comparison gained one physical localization at both boundary seeds. No other photograph changed under agreement.

| Starting comparison | Pooled structural before → after | Mean structural before → after | Physical overlap after |
|---|---:|---:|---:|
| Starting inspector 42 | 88.58% → 88.60% | 74.92% → 75.13% | 415/432 |
| Starting inspector 7 | 88.60% → 88.62% | 74.79% → 74.99% | 414/432 |
| Joint 42 with boundary 42 and context | 88.66% → 88.68% | 75.15% → 75.35% | 416/432 |
| Joint 42 with boundary 7 and context | 88.70% → 88.72% | 75.20% → 75.40% | 416/432 |

The [audit output](curved_consensus_scores.txt) lists the control, rule, number of targets passed and structural and combined scores. Each group gives pooled Dice, mean Dice, overlap count and healthy alarms. All four agreement comparisons retained all 15 pooled targets and zero healthy alarms. This is a retrospective recovery of a previously known case. The four comparisons share the same two fitted surface networks.

## Does agreement survive a new pair of surface fits?

**It did not reproduce with seeds 13 and 29.** Both rediscovered the surface. Of the 109 eligible boxes, only 069 received any warning. Seed 13 found 753 correct pixels out of 764 highlighted. Seed 29 returned an empty mask, so their agreement also returned an empty mask. Neither alerted on a healthy box. The numerical gain above is specific to the original pair of surface fits.

Run `python -B -m curved_stability "${roots[1]}" | cmp - curved_stability_results.txt` to reproduce the [additional fits](curved_stability_results.txt). Each changed row gives annotated, correct and predicted pixel counts for the first fit, second fit and agreement.
