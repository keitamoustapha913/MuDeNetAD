# Learning where to center the outline

In the [previous study](SHARED_INNER_LANDMARK.md), a fixed gray average selected a dark spot inside a piece of fruit. Moving the center by just one pixel in each direction changed how much of a small defect the network could outline. We tested whether healthy examples and simulated marks could teach the inspector which colors and nearby pixels should carry the most weight.

## What changed

The earlier check gave each of 49 neighboring pixels equal weight after conversion to gray. The new check learns a single convolution filter with 21 × 21 weights for each of three color channels. The weights are positive and sum to one. This limits the model to learning a weighted average. It still assumes darkening is suspicious.

Each training step pairs 32 healthy patches with copies containing artificial dark ellipses of varying size, depth and position. A binary classification loss trains the weights and a bias for 300 steps. After training, we replace the classifier boundary with the lowest filter response observed anywhere in the allowed search area on 192 training and 124 validation crops. The inspector scans each new crop and uses the lowest response for both the alarm and the center of the outline.

Healthy training patches still use the old center estimate. Item discovery, the search radius, the decision to check only empty predictions, the healthy minimum rule and the [outline method](SHARED_INNER_LANDMARK.md) remain unchanged. No product name, test annotation or manually supplied product coordinate enters training.

## Real photos

Only breakfast boxes qualified. The learned alarm with the old center reproduced every previous mask. Using the learned center moved the outline on damaged box 061 from row 45, column 36 to row 46, column 37 within the crop. Both runs saw the same 216 annotated pixels.

| Seed | Method | Predicted pixels | Correct pixels | Dice on 061 | Mean Dice over 90 damaged boxes |
|---|---|---:|---:|---:|---:|
| 42 | Fixed center | 160 | 157 | 83.51% | 62.457% |
| 42 | Learned center | 177 | 170 | 86.51% | 62.490% |
| 7 | Fixed center | 161 | 150 | 79.58% | 59.191% |
| 7 | Learned center | 157 | 150 | 80.43% | 59.201% |

The first run included 13 more correct pixels and four more incorrect ones. The second removed four incorrect pixels. No other test box changed. The inspector still missed 15 and 19 damaged boxes. This comparison informed the choice of center, so the one improved example is retrospective.

## Would the filter find more marks on other fruit?

We withheld the last 255 healthy training photos from this stage. They yielded 512 eligible crops in each run. We checked each clean crop, then placed a sharp circular mark near its original dark spot, offset by up to four pixels per axis. The radius varied from three to nine pixels and darkening from 20% to 80%. A hit requires an alarm with its center inside the artificial mark. Both methods saw the same edits within a run. Edits differed between runs.

| Seed | Clean alarms, fixed / learned | Simulated marks found, fixed / learned |
|---|---:|---:|
| 42 | 1 / 1 | 320 / 314 |
| 7 | 1 / 1 | 308 / 317 |

These are crop counts before the full inspector applies its other checks. The simulated test favors marks near the old center. Neither method consistently found more marks. The evidence supports replacing the fixed weights on this benchmark, with no established improvement in detection on new products.

## Reproduction

The [seed 42](shared_landmark_filter_42.txt) and [seed 7](shared_landmark_filter_7.txt) reports use the [previous column definitions](SHARED_INNER_LANDMARK.md#reproduction). The prior row precedes both landmark methods. Fixed reproduces the previous study, aligned uses the learned alarm with the old center, and joint uses the learned center as well. The challenge line on standard error gives the seed, crop count, two clean alarm counts and two simulated hit counts, fixed first in each pair.

We refit the filters and outline networks from original photos with saved pre-landmark masks. The four ineligible products retained archived scores after healthy eligibility checks. To recompute eligible prior predictions as well, run from the project root.

```bash
set -eo pipefail
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_landmark_filter_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_landmark_filter_${seed}.txt" -
done
```
