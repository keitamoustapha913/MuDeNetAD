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
