# One inspector tested directly on 1,568 photographs

The [previous replay](SHARED_SPAN.md) still used broad fixed-region predictions on juice bottles. Bottles contributed 3.67 / 3.80 million incorrect logical pixels. In the first run none of the last 22 logical bottle cases had any correct overlap. The new [inspector](normal_parts/shared_live.py) integrates the existing motion detector with four recently tested composition methods. We refit from healthy images and predicted on each new photo at seeds 42 and 7. The predictions use no archived counts or masks.

## How to inspect an image

Use the repository's vision environment. Supply normal training and validation images of the same product. The example uses the standard BGR reader with a 640-pixel long edge.

```python
from pathlib import Path
from normal_parts.data import load_normals, read
from normal_parts.shared_live import Inspector

root = Path(".artifacts/five/pushpins")
inspector = Inspector.learn(
    load_normals(root / "train/good"),
    load_normals(root / "validation/good"),
    seed=42,
)
image = read(root / "test/good/000.png")
mask = inspector.predict(image)
```

The same code tries the following methods in order, keeping the first eligible fit. Training receives arrays and a seed. Product names appear only in evaluation. If all methods decline, training raises an error.

| Healthy image evidence | Method selected in both runs |
|---|---|
| Regular array of cells | [Occupancy and dividers](SHARED_CELLS.md) on pushpins |
| Multiple stable colored regions | [Material presence](SHARED_PRESENCE.md) on breakfast boxes |
| Two separated supports and intervening material | [Component and path prediction](SHARED_SPAN.md) on connectors |
| Repeated mobile objects | [Learned inventory](MOVING_ROLES.md) on screw bags |
| Remaining collection with stable moving regions | [Motion, context and pixel prediction](SITE_MOTION_FOREGROUND.md) on bottles |

Each category has a separate fitted model. The selection order, several geometry assumptions and mask rules are manual. The detector has no single shared set of neural weights. Testing on a new product remains necessary. The benchmark informed development, so these are retrospective results separate from the higher-scoring hybrid pipeline.

## Results

Pooled Dice percentages include false positives on healthy photos. Each pair shows seeds 42 / 7. A hit means at least one correct pixel.

| Product | Logical Dice | Structural Dice | Combined Dice | Logical hits | Physical hits | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 86.76 / 86.89 | 85.84 / 86.09 | 86.65 / 86.82 | 141 / 141 | 92 / 94 | 4 / 7 |
| Breakfast box | 75.70 / 76.22 | 51.12 / 52.19 | 69.03 / 69.76 | 75 / 75 | 35 / 34 | 1 / 1 |
| Screw bag | 84.20 / 84.25 | 1.09 / 0.88 | 80.52 / 80.64 | 89 / 92 | 7 / 4 | 1 / 1 |
| Pushpins | 93.76 / 93.68 | 11.55 / 11.46 | 90.86 / 90.79 | 91 / 91 | 17 / 17 | 0 / 0 |
| Splicing connectors | 86.63 / 86.66 | 14.72 / 14.30 | 83.03 / 82.71 | 80 / 80 | 10 / 11 | 0 / 0 |
| All products | 83.96 / 84.12 | 48.16 / 48.78 | 79.45 / 79.65 | 476 / 479 | 161 / 160 | 6 / 9 |

Both runs passed 9 of 15 targets. Breakfast boxes missed all three and the other physical shortfalls were bags, pins and connectors. Across 561 logical cases, mean per-photo Dice was 68.80 / 68.83. Across 432 damaged products it was 21.27 / 21.52. Physical coverage is especially poor on screw bags. The pooled total gives larger defects more influence.

## What changed

The earlier replay scored 77.84 / 77.82 logical, 37.01 / 35.67 structural and 72.11 / 72.53 combined. The direct routes reproduce every earlier box, pin and connector pixel count. Two changes affect the comparison.

- The mobile model runs directly. Omitting the earlier generic window and extent reviews changed nine / two screw-bag counts. We verified all 341 against the original mobile model. Bag structural Dice fell from 5.46 / 1.76 to 1.09 / 0.88. Keeping the old bottle results and changing only bags yields 77.90 / 77.82 logical Dice across all five.
- The bottle model aligns images, learns moving regions, checks component relationships and compares local appearance to normal examples. We disabled only the joint conflict alarm while retaining context for variant resolution. Bottle logical Dice fell to 72.00 / 69.52. Of the 22 logical cases numbered 120 through 141, 14 / 12 retained overlap. Enabling the alarm gave 22 / 22 in each run. Bottle structural Dice stayed unchanged.

## Reproduction

The [runner](normal_parts/shared_live_check.py) predicts before loading annotations. The files are split for independent jobs. The [report](normal_parts/shared_live_report.py) computes all metrics from fresh counts and audits coverage against previous archives. Equality of counts does not establish bitwise equality of masks.

```bash
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(.artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    python -B -m normal_parts.shared_live_check "$seed" ~/Downloads/juice_bottle | gzip -9n | base64 | cmp - "shared_live_motion_$seed.txt" || exit 1
    python -B -m normal_parts.shared_live_check "$seed" "${roots[@]}" | gzip -9n | base64 | cmp - "shared_live_other_$seed.txt" || exit 1
done
python -B -m normal_parts.shared_live_report
python -B -m unittest tests.test_shared_live
```
