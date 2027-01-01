# Finding unusual colors and exposed background

A bag can contain the right number of parts and still have a tear. The [previous inspector](SHARED_CELL_DETAIL.md) highlighted some of the damage in only 26 / 24 of 82 damaged bags. We tested two clues that do not depend on recognizing the parts.

* Learn which colors occur anywhere in healthy training images. Compare small and large neighborhoods with the strongest responses on healthy validation images. Outside a stable enclosure, require agreement across scales and keep any existing warning.
* Check healthy images for a stable enclosure. Only screw bags qualified. Here a strong color region can replace a limited earlier warning. If the inspector still sees nothing, a neural model trained with simulated holes looks for exposed background.

The code uses no product names or supplied coordinates to choose the review. The scale, size and replacement rules were chosen by hand with benchmark feedback. Allowing unrestricted color replacement across products left only eight passing targets per run.

## What changed?

Each pair shows seeds 42 and 7 on the same photographs. The middle two comparisons only fill empty predictions and omit color review.

| Screw bag check | Pooled structural Dice | Mean structural Dice per damaged photo | Photos with any overlap out of 82 |
|---|---:|---:|---:|
| Previous inspector | 14.21 / 24.39% | 16.37 / 16.10% | 26 / 24 |
| Background depth alone added | 33.00 / 39.76% | 28.77 / 27.52% | 39 / 36 |
| Neural background check alone added | 35.40 / 42.09% | 30.74 / 29.49% | 41 / 38 |
| Selected color and neural review | 45.79 / 49.11% | 39.59 / 39.52% | 46 / 45 |

| Product | Logical Dice | Structural Dice | Combined Dice | Damaged photos with any overlap |
|---|---:|---:|---:|---:|
| Juice bottle | 86.82 / 86.99% | 85.75 / 86.09% | 86.71 / 86.90% | 93 / 94 of 94 |
| Breakfast box | 81.30 / 81.32% | 76.30 / 75.38% | 80.62 / 80.36% | 49 / 49 of 90 |
| Screw bag | 84.18 / 84.23% | 45.79 / 49.11% | 83.56 / 83.67% | 46 / 45 of 82 |
| Pushpins | 93.76 / 93.68% | 62.04 / 62.01% | 93.28 / 93.21% | 50 / 50 of 81 |
| Splicing connectors | 86.63 / 86.67% | 78.90 / 77.84% | 86.21 / 86.19% | 48 / 42 of 85 |
| All five pooled | 85.42 / 85.47% | 76.91 / 76.42% | 84.70 / 84.68% | 286 / 280 of 432 |

Across all five products the review gained 25 / 26 damaged photos and 1 / 2 logical cases with some overlap. Healthy warnings stayed at 12 / 19 of 575. Mean structural Dice per damaged photo rose from 41.78 / 41.27% to 46.88 / 46.40%. A single overlapping pixel counts as a hit. Large masks dominate pooled Dice. Eleven of fifteen pooled targets pass and four structural targets remain open. Objects made of familiar colors can still escape this check.

## Reproduce the comparison

Use the repository vision environment. The archive stores pixel counts for replay alongside the previous review. The live check refits each changed route and compares predicted area, annotated area and overlap per photograph.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.shared_intrusion_check "${roots[@]}" | gzip -9n | base64 > shared_intrusion.txt
python -B -m normal_parts.shared_intrusion_report
for seed in 42 7; do
    for i in 1 2 4; do
        python -B -m normal_parts.shared_intrusion_live "${roots[i]}" "$seed"
    done
done
python -B -m unittest tests.test_shared_intrusion
```

For inference call IntrusionReview.learn(train, valid, seed) with healthy arrays as in the [live example](SHARED_LIVE.md), then predict(image). The review is optional. The default Inspector remains unchanged.
