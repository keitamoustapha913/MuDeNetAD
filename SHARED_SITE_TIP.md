# Where should a moving part end?

A pin can turn inside its compartment. The same spot in a photograph can show a tip in one image and empty space in the next. After the [patch review](SHARED_POSE.md), both runs still missed 31 of 81 damaged pushpin photos completely. Many misses involved short or bent tips.

## First test on all five collections

We trained a denoising autoencoder on healthy images to compress local brightness, color and texture into 12 numbers. We estimated the mean and covariance of those numbers either across the image or at each location, using every third training image. The pooled reference also subsamples the flattened grid. We measured how far a patch was from each reference using regularized Mahalanobis distance. Healthy validation photos set the alarm limits.

Each control fills empty predictions with the connected region around the strongest warning at 55% of its peak after 3 × 3 smoothing. Pairs are seeds 42 and 7 on the same 1,568 photographs.

| Reference | Structural Dice | Damaged photos with overlap out of 432 | Healthy alarms out of 575 |
|---|---:|---:|---:|
| Previous inspector | 77.30 / 76.67% | 292 / 286 | 12 / 19 |
| Whole image | 76.46 / 75.82% | 292 / 287 | 32 / 32 |
| Camera location | 77.13 / 76.50% | 293 / 288 | 22 / 29 |
| Geometric mean of both distances | 77.10 / 76.51% | 293 / 287 | 21 / 27 |

We left these controls out of the selected inspector. None improved pooled structural Dice. Position alone did little to distinguish a shortened tip from an intact tip pointing elsewhere.

## Second test in the coordinates of the part

The optional TipReview reuses the recurring grid detector and the [existing extension classifier](normal_parts/grid_extension.py). Only pushpins qualified for this route. The system aligns the colored body with a template derived from healthy items and estimates the typical length of the narrow part extending beyond it.

We generated training examples by cutting or bending that extension in healthy crops. A new network learns both the change type and a pixel mask covering the affected original and displaced areas. We compared its rankings with those from the earlier classifier. Both can use a measure of how much of the expected straight extension is visible. The final method ranks with the earlier classifier plus that measure and uses the new network to draw the mask.

| Pushpin comparison | Pooled structural Dice | Mean structural Dice per damaged image | Hits out of 81 | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|
| Previous inspector | 62.04 / 62.01% | 47.00 / 47.43% | 50 / 50 | 0 / 0 |
| New classifier and mask | 65.16 / 65.06% | 60.56 / 63.92% | 67 / 70 | 1 / 25 |
| Add straight extension evidence | 65.38 / 65.09% | 63.62 / 65.00% | 72 / 72 | 3 / 24 |
| Earlier ranking and geometric mask | 66.08 / 65.60% | 64.25 / 65.48% | 72 / 73 | 0 / 11 |
| Earlier ranking and neural mask | 65.51 / 65.61% | 63.62 / 65.40% | 72 / 73 | 0 / 11 |
| Neural mask with size and confidence checks on empty predictions | 65.62 / 66.07% | 63.70 / 65.32% | 72 / 73 | 0 / 0 |
| Also review existing small warnings | **67.40 / 67.92%** | **65.23 / 67.04%** | **74 / 75** | **0 / 0** |

The neural mask alone did not consistently outperform the geometric mask. Tiny predicted regions caused false alarms. We require at least a quarter of the estimated straight area and an additional score margin below half the area. Oversized masks use the tighter 75% probability contour. On photos 013 and 073 the earlier warning missed the defect entirely. We allowed a smaller prediction to replace an existing warning up to four straight areas in size when both rankings exceed their validation limits by at least ten score units. This compares scores and sizes, without requiring the two classifiers to pick the same location.

The selection criteria reflect inspection of this benchmark. The models train on healthy examples, but the synthetic edits, alignment procedure and cutoffs are engineered. Both runs still miss six or seven damaged photos. A hit can be just one overlapping pixel. The next limitation is outline quality, particularly on photos 047, 049 and 050, which have the largest remaining sums of missed and extra pixels in both runs.

## Five-product totals

Only the array route changed. The other four products reuse the earlier counts. Pooled logical Dice is 85.42 / 85.47%, structural Dice 77.36 / 76.74% and combined Dice 84.74 / 84.71%. Mean structural Dice per damaged image rose from 47.76 / 47.16% to 51.17 / 50.84%. The review recovered 24 / 25 damaged photos without additional healthy alarms. Eleven of fifteen pooled targets pass. The gains are retrospective and do not establish transfer to new products.

## Reproduction

Use the repository vision environment. The first loop measures the camera controls. The tip archive and live comparison cover every pushpin photo. The live comparison retrains the full route and checks annotated area, predicted area and overlap per photo.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7; do
    for root in "${roots[@]}"; do
        python -B -m normal_parts.shared_site_code_check "$root" "$seed" | gzip -9n | base64 -w0
        echo
    done > "shared_site_code_$seed.txt"
    python -B -m normal_parts.shared_site_tip_check "${roots[3]}" "$seed" | gzip -9n | base64 > "shared_site_tip_$seed.txt"
    python -B -m normal_parts.shared_site_tip_live "${roots[3]}" "$seed"
done
python -B -m normal_parts.shared_site_code_report
python -B -m unittest tests.test_shared_site_code
```

For inference call TipReview.learn(train, valid, seed) with healthy arrays, then predict(image). The default Inspector remains unchanged.
