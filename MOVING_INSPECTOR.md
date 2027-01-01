# Running the mobile inventory experiment on a new photograph

The [earlier comparison](MOVING_EXCESS.md) combined saved pixel counts across experiments. The [inspector](moving_inspector.py) fits from healthy photographs and accepts a single image. It receives no product name, photo identifier, benchmark prediction or annotation. Its output is a boolean mask at the input working resolution.

Use the environment in [the setup guide](LIVE_INVENTORY.md). The reader resizes each BGR image to a 640-pixel long edge.

```python
from pathlib import Path
from moving_inspector import MovingInspector, prepare
from normal_parts.data import load_normals, read

root = Path(".artifacts/cross/screw_bag")
data = prepare(load_normals(root / "train/good"), load_normals(root / "validation/good"))
if data is None:
    raise ValueError("No compatible recurring inventory found")
inspector = MovingInspector(data, seed=42)
mask = inspector.predict(read(root / "test/good/000.png"))
```

Preparation can abstain when no recurring patch population or stable remaining region count is found. The earlier search across five products qualified only screw bags. An abstention does not establish that the product is healthy.

The crop network checks for extra copies first. If it finds any, the inventory encoder marks the overrepresented groups. Otherwise the inspector checks for a confirmed shortage, an incompatible mix or too little remaining material. These checks use the estimated free space as their common warning area. The ordering, patch search, region extraction and outline rules are still engineered. Physical damage needs separate treatment.

## Reproduction

The first command learns two models and predicts before reading the annotation for each photo. Only the second command loads the previous experiments. It checks annotation area, intersection and predicted area separately for every test image at each seed. Equal counts cannot prove that the masks themselves are identical.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_inspector_check .artifacts/cross/screw_bag | cmp - moving_inspector_results.txt
python -B -m moving_inspector_audit
python -B -m unittest tests.test_moving_inspector tests.test_moving_excess tests.test_moving_remainder tests.test_moving_balance tests.test_moving_evidence
```

Both direct fits matched all three counts for every one of the 341 test photographs at seeds 42 and 7. Pooled Dice reached 83.90% logical, 0.89% structural and 80.31% combined. Mean Dice per affected image reached 35.31%, 0.56% and 22.30% respectively. Only 52 of 137 logical photos and 4 of 82 damaged photos had any overlap. All 122 healthy images stayed clear. The imbalance explains why pooled combined Dice alone gives an incomplete picture of performance. The benchmark informed development and these results are separate from the five-product hybrid inspector.
