# Learning how the space between items normally looks

The [loose material study](SHARED_LOOSE_PATCH.md) left 20 and 24 damaged breakfast boxes with no overlap. Examining those misses revealed a blind spot. A defect can sit on the exposed tray between pieces of fruit. The item detectors concentrate on the fruit itself. A fixed reference photo would also be misleading because the fruit moves between boxes.

## How the check works

The existing neural [material model](SHARED_BLENDS.md) and [inventory model](SHARED_PORTIONS.md) identify a region containing recurring objects. This study uses the area swept out by the objects in healthy training photos. Only breakfast boxes qualified among the five collections.

In each new photo the inspector looks for bright, weakly colored gaps inside that area. It chooses brightness and saturation cutoffs from the photo using Otsu's method. It measures the difference between the original brightness and three increasingly blurred views. It averages the absolute difference over 11 by 11 pixels and ignores the edges of the gap where ordinary fruit boundaries would give strong responses.

For each blur scale (1, 2 and 4 pixels), the limit is the largest response across 96 healthy training and 62 healthy validation photos. A warning requires one pixel to exceed all three limits. It then uses all pixels exceeding at least one limit in that region to estimate the outline. The check runs only if the previous inspector gave no warning.

## What made a difference?

Each pair shows seeds 42 and 7 on the same 275 test photos. A hit means any overlap. Mean Dice gives each damaged photo equal weight.

| Method | Healthy alarms out of 102 | Hits out of 90 | Pooled structural Dice (%) | Mean structural Dice (%) |
|---|---:|---:|---:|---:|
| Previous inspector | 1 / 3 | 70 / 66 | 88.061 / 87.589 | 58.931 / 55.768 |
| Any scale, fixed expansion | 6 / 8 | 74 / 70 | 88.244 / 87.775 | 61.363 / 58.200 |
| Require agreement, no expansion | 1 / 3 | 74 / 70 | 88.131 / 87.658 | 59.560 / 56.397 |
| Agreement, fixed expansion | 1 / 3 | 74 / 70 | 88.404 / 87.932 | 61.363 / 58.200 |
| Agreement, adaptive expansion | 1 / 3 | 74 / 70 | 88.340 / 87.871 | 61.407 / 58.244 |

Agreement removed five new healthy alarms per run. Both expansions stay inside the exposed area. The typical gap radius was 44 pixels, measured as the median largest distance from the edge in healthy training images. The fixed version expands by half that radius. The adaptive version expands by the root mean square distance of warning pixels from their center, capped at the typical gap radius.

We kept the adaptive version for its slightly higher mean per damaged photo. The fixed version achieved higher pooled Dice. The difference in the means is only 0.044 percentage points and two of the four outlines got worse.

| Damaged photo | Annotated pixels | Adaptive predicted pixels | Correct pixels | Fixed Dice | Adaptive Dice |
|---|---:|---:|---:|---:|---:|
| 006 | 14,560 | 15,816 | 10,346 | 47.87% | 68.12% |
| 015 | 6,383 | 2,102 | 1,742 | 53.95% | 41.06% |
| 019 | 1,466 | 2,626 | 1,142 | 44.51% | 55.82% |
| 022 | 8,878 | 17,290 | 7,567 | 72.55% | 57.83% |

These were the only changed predictions in both runs. The inspector still missed 16 and 20 damaged boxes. Widely separated warnings can cause excessive expansion, especially on 022. The new scoring and expansion rules are engineered. Test failures informed development, so the four recoveries provide limited evidence about unseen products.

## Reproduction

Run from the repository root with the five collections extracted.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_gap_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_gap_${seed}.txt" -
done
```

The command refits the previous inspector for eligible products. Recorded evaluations reused saved previous masks, verified the prior scores and refitted the gap checks. A separate replay using independently fitted inventory regions reproduced all breakfast box rows. The other four products retained their archived scores after healthy eligibility checks. See [seed 42](shared_gap_42.txt) and [seed 7](shared_gap_7.txt) in the [connector report format](SHARED_CONTACT_PATH.md).
