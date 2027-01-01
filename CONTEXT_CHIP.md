# Learning missing edges when damage shifts the center

The [complete inspector](CONTEXT_COMPLETE_CELLS.md) missed 13 physical defects in every fit. Several components had lost part of their colored edge. For example, photos 010 and 011 still had about 143 and 148 colored pixels in their aligned crops. A size cutoff alone can miss damage when the remaining area is plausible.

## A normal-only segmentation experiment

We align each discovered component and keep the largest connected region with color contrast above the threshold estimated from normal training images. The network receives a centered binary crop. During training we randomly reflect crops and cut away roughly 4 to 40 percent of the foreground along an angled line. One third of each batch stays intact. The target is the part we removed. We train a dense network to predict the missing pixels and exclude observed material from the result.

The fixed control leaves the crop in its original coordinates after the synthetic cut. The second version estimates the new center of mass and principal axis from the remaining material. We transform both the input and missing-pixel target using that estimate. This tests whether learning the alignment error caused by a chip helps the detector recognize real damage.

We compare the sum of predicted missing-pixel scores against the highest sum on healthy validation components. We test two pixel thresholds, 0.35 and 0.65. We also compare three places in the existing inspection order. A proposal can fill an empty mask, also replace a direction warning, or take priority over every earlier prediction. Decisions use the original inspection route, never the defect class. Selection among alternatives uses this development benchmark.

## What changed?

The following comparison uses the 0.35 cutoff and allows replacement of empty and direction warnings. The first two training variants use only the validation score limit.

| Seed | Previous structural Dice | Fixed synthetic crop | Recentered synthetic crop | Recentered with healthy shape check |
|---|---:|---:|---:|---:|
| 42 | 71.484% | 71.643% | 73.183% | 73.265% |
| 7 | 71.282% | 71.210% | 73.263% | 73.350% |
| 13 | 69.352% | 69.464% | 70.903% | 70.983% |
| 29 | 68.881% | 68.754% | 70.728% | 70.810% |

All four recentered models flagged healthy photograph 031. Using the largest score across training and validation suppressed this warning for only two seeds. We also compared each proposed silhouette with its nearest healthy training silhouette. Distance counts the pixels where the two binary crops disagree. We allow a chip warning only when this distance exceeds the largest nearest-neighbor distance among healthy validation components. The cutoff was 30 pixels. This check cleared the healthy alarm in all four fits.

Giving chip predictions unconditional priority removed useful warnings. At seed 42 it reduced structural Dice to 64.23% and logical coverage to 90 of 91. The [optional wrapper](context_chip_review.py) therefore preserves warnings from the other checks and only revisits empty or direction predictions.

| Primary seed | Physical defects reached | Mean structural Dice | Logical Dice | Combined Dice |
|---|---:|---:|---:|---:|
| 42 | 71/81 | 65.265% | 93.629% | 93.327% |
| 7 | 73/81 | 66.194% | 93.613% | 93.314% |
| 13 | 69/81 | 62.759% | 93.633% | 93.298% |
| 29 | 68/81 | 62.205% | 93.630% | 93.300% |

Photos 010, 012, 014 and 027 gained correct overlap in every fit. Photo 008 gained overlap in runs 7 and 29. No earlier overlap was lost. All 91 logical cases retained correct overlap and all 138 healthy photos stayed clear. For example, on photo 010 the previous direction mask had zero correct pixels. At seed 42 the chip model localized 170 of 300 annotated pixels with a 220-pixel warning.

The per-image check retrained each chip model and reproduced the original recentered proposal counts at 0.35 for every photograph. The combined figures use those proposals and the saved routes and pixel counts of the four earlier complete inspector runs. They do not measure an independent test set or a full retraining of the combined wrapper. The default inspector and [hybrid benchmark](FIVE_PRODUCT_PROGRESS.md) are unchanged.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/five/pushpins
for seed in 42 7 13 29
do
    python -B -m context_chip_check "$root" "$seed" | cmp - "context_chip_$seed.txt"
    python -B -m context_chip_review_check "$root" "$seed" | cmp - "context_chip_review_$seed.txt"
done
python -B -m context_chip_audit
python -B -m context_chip_review_audit
python -B -m unittest tests.test_context_chip tests.test_complete_cells tests.test_context_completion tests.test_context_cells tests.test_context_direction tests.test_context_cell_review
```
