# Does preserving variation inside a healthy range help?

The [balanced edit test](SITE_PATCH_SPECIALISTS.md) found that many simulated replacements gave the network zero signal throughout its 5 by 5 field of view. Calling those pixels healthy during training reduced structural Dice. This experiment keeps the training labels and changes the information available to the classifier.

Imagine a location with normal brightness ranging from 60 to 100 and an average of 80. The range features give both 80 and 90 zero brightness excess. The added features measure how far each is from 80, divided by the usual variation at that location. We take absolute deviations for all 12 color and texture measurements, with a minimum standard deviation of three feature units to handle near-constant regions. We apply the same log transform as for range features.

## Controls

Each held-out product supplies healthy references and validation photos. The other four products supply the synthetic training crops using the balanced schedule. Their last 48 healthy photos are excluded from both reference estimates. The two classifiers have 24 inputs, identical initial weights and the same 240 training updates. Only one receives the 12 additional measurements. The control receives zeros in their place. This control has different initial weights from the earlier 12-input model, so comparisons with that model also reflect initialization and input width.

Both detectors can start a warning using the same direct projection rule. They can also start one when their local average score exceeds all healthy validation averages. Each outline grows through connected locations above zero and the healthy median. We exchange starting locations between the two networks to measure how much the result depends on the outline. The two union variants share exactly the same starting locations.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_patch_ranges --typical "${roots[@]}"
python -m unittest tests.test_site_patch_typical tests.test_site_patch_specialists tests.test_site_patch_ranges tests.test_site_grid_resolution tests.test_site_transfer_residual
python - "${roots[@]}" <<'PY'
from pathlib import Path
import sys
import numpy as np
from normal_parts import site_patch_typical as study

for root in map(Path, sys.argv[1:]):
    train = np.stack([study.gr.read_grid(p) for p in sorted(root.glob("train/good/*.png"))])
    print(root.name, (100 * study.audit(train)).round(3))
PY
```

The audit compares each synthetic edit with the correct unmodified photo after rotating the source order. It counts positive training pixels whose entire 5 by 5 neighborhood within the sampled crop is identical in the two representations of that photo, one before and one after editing. This includes nonzero observations that did not change. Rows give ranges alone and ranges with distances. Columns give color shifts, within-photo moves and cross-photo replacements.
