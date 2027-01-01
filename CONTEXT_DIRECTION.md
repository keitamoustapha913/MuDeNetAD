# Which end of the component should we inspect?

The previous alignment compared brightness at both ends of a component and placed the brighter end on the right. When the thin extension bends away from the centerline, a divider may be brighter than the actual extension. Examination of the development annotations showed the affected tip on the left in multiple missed cases, including photos 072, 073 and 079.

## Learning direction from healthy bodies

We kept the initial alignment as noisy supervision. The direction network sees a square centered on the colored body. The learned start of the extension determines its size. The input is the difference between the strongest and weakest color channel. The network scores each normal crop and its horizontal reflection. Training encourages the original orientation to win, so recurring asymmetry in the body can outweigh occasional wrong brightness labels.

At prediction time the higher scoring orientation wins. We reflect the coordinate transform together with the pixels to project predictions back to the original photograph. The detector still relies on an engineered grid search, principal-axis alignment, synthetic deformations and thresholds. No real anomaly labels enter fitting.

## Did direction improve?

On 1,035 components in healthy validation images we counted how often less than half of the expected thin extension exceeded the learned brightness cutoff. This is a measure of visible support, not a manual direction annotation.

| Alignment | Components with weak support | Average visible fraction |
|---|---:|---:|
| Original brightness comparison | 139 | 70.25% |
| Learned direction, seed 42 | 111 | 70.94% |
| Learned direction, seed 7 | 109 | 70.99% |

The network reversed 65 and 64 validation crops. The average improvement was small. The strongest effect was on how the [bend detectors](CONTEXT_BEND.md) responded to damaged components.

## What should the warning cover?

We refitted the bend detectors using the corrected direction for training, calibration and evaluation. We also refitted the [missing-extension classifier](CONTEXT_TAIL.md). For bent components we compared broad brightness masks with a bank of candidate shapes. We partially rotate the normal extension around several possible starting points, score each shape against local bright ridges and divide by the square root of its area. We test the best matching shape alone and its union with the undeformed extension. The shapes are estimated from normal images. The rotation range and sampling are hand selected.

## Results on pushpins

The starting point is the [brightness control](CONTEXT_GLARE.md) applied to the [color-priority inspector](CONTEXT_PALETTE_MERGE.md). We use each extra review only for empty predictions. In the repeated rows both direction models must warn on the same photo for the same type of defect. This does not require the two outlines to overlap. The primary model determines which outline to use. The two columns therefore share the same confirmation models and are not independent replications.

| Review | Structural Dice at 42 / 7 | Mean structural Dice per damaged photo | Damaged photos with overlap out of 81 | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|
| Starting point | 69.84 / 69.56% | 52.18 / 52.57% | 55 / 57 | 0 / 0 |
| Brightness bend classifier, broad outline | 67.32 / 68.28% | 58.74 / 60.51% | 66 / 70 | 2 / 1 |
| Same classifier, fitted shape plus straight extension | 70.60 / 70.48% | 60.69 / 62.46% | 66 / 70 | 2 / 1 |
| Repeated bend warnings, fitted shape plus straight extension | 71.08 / 70.88% | 60.06 / 59.89% | 65 / 66 | 0 / 0 |
| Repeated bend and repeated missing-end warnings | **71.48 / 71.28%** | **61.84 / 61.67%** | **67 / 68** | **0 / 0** |

The final comparison retains 93.386 / 93.367% logical Dice and reaches 93.061 / 93.042% combined Dice. The review recovers 12 and 11 additional damaged photographs. It still misses 14 and 13, respectively. It was selected after examining errors on this same benchmark. The results combine separate per-photo records with the earlier inspector. The default [five-product hybrid](FIVE_PRODUCT_PROGRESS.md) is unchanged.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/five/pushpins
for seed in 42 7
do
    python -B -m context_direction_check "$root" "$seed" | cmp - "context_direction_$seed.txt"
    python -B -m context_direction_check "$root" "$seed" --curve | cmp - "context_curve_$seed.txt"
done
python -B -m context_direction_tail "$root" | cmp - context_direction_tail.txt
python -B -m context_direction_audit
python -B -m context_curve_audit
python -B -m context_direction_verify "$root"
python -B -m unittest tests.test_context_direction tests.test_context_bend tests.test_context_cells tests.test_context_tail tests.test_context_completion tests.test_context_glare
```

The [single-image reviewer](context_direction_review.py) refit both models and reproduced the batch pixel counts for the visible missing-end and fitted bend proposals on all 310 photos at each seed. An image without any visible component yields no tip proposal. The inventory detector handles empty cells. The direction review is intended for use only after an empty prediction from the previous inspector.
