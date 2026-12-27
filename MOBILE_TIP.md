# Finding a missing end when a part can rotate

A detector that follows visible texture can stop at the last remaining thread. That leaves an empty prediction precisely where a missing screw head should be. A short texture mask alone is ambiguous. In some normal images the texture network also stopped before a perfectly intact head.

## How the check works

1. Align the elongated regions using the [neural foreground](MOBILE_GLARE.md). Sort the pair by length. From 360 normal training photographs, estimate the usual lengths and the 95th percentile of the largest length error in each pair.
2. On pairs close to those usual lengths, use the brighter end as a provisional label. Train a small convolutional network to rank the two ends from central crops. Restricting the crop reduces interference from nearby objects.
3. Learn the extent of the distinctive end from the contrast between the two median end images. Include the observed length tolerance in its outline. Both runs estimated a half-length of 16 pixels. The width comes from the existing learned landmark radius.
4. Compare both ends of each component with the two strongest independently detected landmarks. Require a larger separation than any observed on the 60 validation photographs. Check that the other component has a typical length. The suspect component must be unusually short or its nearest landmark must be at least a typical short component's length away.
5. For an empty warning, project the expected end from the observed length deficit along the learned axis. A full-length component can still have an unfamiliar replacement at its end. In that case the projected region lies inside the visible component.

The length estimates were 114 and 165 pixels for seed 42, and 113 and 164 for seed 7. The detector assumes two separable components. Crop sizes relative to the learned radius, the brighter-end training rule, the confirmation checks and the rectangular projection are engineered choices.

## What changed

| Method | Structural Dice, seed 42 | Seed 7 |
|---|---:|---:|
| Previous result | 80.98% | 80.18% |
| Landmark separation alone | 82.20% | 81.53% |
| Warn at both ends | 81.20% | 80.46% |
| Choose by whole-crop brightness | 81.81% | 81.07% |
| Choose by central brightness | 82.66% | 81.90% |
| Neural ranking with circular outline | 82.48% | 81.74% |
| Neural ranking with square outline | 82.46% | 81.71% |
| Neural ranking with learned rectangular extent | **82.66%** | **81.90%** |

The last method recovered four missed images in both runs. Complete physical misses fell from 14 to 10 and from 15 to 11 out of 82. Mean structural Dice per damaged bag rose from 64.65% to 68.78% and from 63.69% to 67.85%. Logical predictions and good-image warnings stayed unchanged. Separation alone raised a false alarm in each run and recovered one more damaged bag in seed 42.

Central brightness matched the neural ranking on all four changes. The evidence supports using context to locate the missing end. It does not show that learning the ranking was necessary. Test failures informed these experiments, so the gains require confirmation on independent cases.

## Reproduce

Run from the repository root in the vision environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.mobile_tip_check .artifacts/cross/screw_bag /tmp/tips "$seed"
done
python -m normal_parts.mobile_tip_results /tmp/tips
python -m unittest tests.test_mobile_tip
```

Omit the directory argument to replay the committed counts. We extracted endpoints from two independently fitted sets of saved foreground models and trained the ranker again for each set. Calibration and all 341 test records matched at each seed. The other four products retain their earlier archived predictions.
