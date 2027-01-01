# Running inventory and outline correction on new images

The [five-product comparison](BOUNDARY_JOINT.md#screw-bags-and-the-complete-five-product-comparison) found small, consistent increases in pooled Dice after removing low-confidence boundary pixels. The [optional inspector](joint_inspector.py) runs the same sequence on a new photograph. It starts with the existing scene prediction, reviews the inventory and finally applies the shared outline network. An empty prediction stays empty. This preserves existing misses as well as correct decisions on healthy photographs.

In Python, given the five ordered product directories as paths, an existing fitted scene for one of them, and a training seed, use the following. Build the boundary network once for all products. Each product learns its inventory from its own good images. The starting inspector still uses engineered rules. The two review stages use no ground truth at prediction time.

```python
from boundary_affinity import examples, train
from joint_inspector import JointInspector
from normal_parts.data import read

boundary = train(examples(roots, seed), seed)
detector = JointInspector.fit(scene, roots, root, seed, boundary=boundary)
mask = detector.predict(read(photo_path))
```

## Verification without archived prediction masks

Use the ordered [product directories](LIVE_INVENTORY.md) and complete seed 7 [paired checkpoint](PAIRED_LIVE.md) in the repository root. The [live evaluation](joint_inspector_live.py) fits the boundary network and refits each scene, inspector and inventory review. It uses the paired run's verified healthy training landmarks and checks every starting prediction against the original area, overlap and predicted area. Test masks are read after the two predictions for each photo. Model inputs never include those counts. The output lists only changed masks, with annotated, overlapping and predicted pixels.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m joint_inspector_live .artifacts/five/live-both-7 7 "${roots[@]}" > .artifacts/five/joint-live-full.txt
python -B -m joint_inspector_audit 7 .artifacts/five/joint-live-full.txt
python -B -m unittest tests.test_joint_inspector tests.test_boundary_joint tests.test_boundary_joint_report tests.test_partial_inventory tests.test_boundary_support
```

The optional `--indices` argument accepts a subset of root indices for each invocation. Supply the resulting files together to the [audit](joint_inspector_audit.py). It requires all five products, checks the seed, rejects changes in alarm presence and reports losses, ties and wins among changed masks. It then recomputes pooled and per-photo results. Repeating training on the same benchmark checks reproducibility across fits. Blind generalization remains open.

## Fresh seed 7 evaluation

The [five completed product runs](joint_inspector_live_results.txt) refitted the upstream scenes and both review stages using seed 7. The runs used the verified training landmarks and checked the starting counts on each photograph. These are fresh predictions on the same development photographs. They do not include the separate context and moving surface experiments.

| Product | Logical Dice | Structural Dice | Combined Dice before → after | Mean structural Dice per photo |
|---|---:|---:|---:|---:|
| Juice bottles | 87.98% | 87.00% | 87.70% → 87.86% | 77.72% |
| Breakfast boxes | 92.83% | 89.51% | 91.39% → 92.02% | 66.64% |
| Screw bags | 96.13% | 85.58% | 92.65% → 95.91% | 76.37% |
| Pushpins | 94.50% | 85.43% | 94.22% → 94.36% | 80.90% |
| Splicing connectors | 96.02% | 89.36% | 95.58% → 95.67% | 73.27% |
| **All products** | **94.00%** | **88.69%** | **92.28% → 93.47%** | **74.88%** |

Every pooled score improved. Across the 620 changed masks, 337 logical and 137 physical outlines improved, while 77 logical and 69 physical outlines became less accurate. Mean combined Dice rose from 82.48% to 82.86%. All 561 logical cases and 413 of 432 damaged products received some correct overlap. All 575 healthy products remained clear. The 19 physical misses were unchanged.

Run `python -B -m joint_inspector_audit 7 joint_inspector_live_results.txt` to recount these results without retraining. The saved row order follows the completed product batches 0, 3, 1, 2, 4. Product names identify rows independently of order.
