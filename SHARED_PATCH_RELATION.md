# What should connect these two parts?

The [grayscale detector](SHARED_PATCH_BODY.md) could locate a part whose color had disappeared, but it missed 80 / 78 of 108 logical connector defects. Two ends can look normal and match each other while disagreeing with the wire between them. We tested whether the material between two discovered parts predicts their expected size. This builds on the earlier [pair spacing](SHARED_PAIRSPAN.md) and [link](SHARED_LINK.md) studies using the standalone detector's own learned body outlines.

## Learning on healthy examples

The selection procedure ran on all five products. Only connectors qualified. Each of the 96 training and 60 validation photos had two detected bodies. The model uses the line joining their centers as its coordinate system. It receives no product names, terminal coordinates or list of wire types.

- Measure each body's width across the pair axis and depth along it using the first and last percentiles. Estimate the gap from the two half depths.
- Measure color strength by the difference between the strongest and weakest channels. Use half the median training Otsu threshold, which gave 51 on this collection. In the middle 80% of the gap, divide the median color by its largest channel. Estimate coverage as the number of colorful pixels per pixel of gap length in this interval.
- Train a network with 24 hidden units to predict average body width and coverage from the three normalized color values. Scale the two targets by their training means. Train a second copy with target photos shuffled. Each copy gets its own tolerance of 1.5 times the largest absolute healthy error, with a minimum of 12% of the training mean.
- A width disagreement highlights the link and the bands between expected and observed body edges. Too much material highlights colorful pixels in the gap. Coverage below half the smallest healthy value suggests an absent link and highlights the gap across the mean width.
- Compare the median sideways positions of colored pixels at either end. Trigger above the largest healthy difference. The first version sampled 10–25% of the way into the gap from either end. Curved wires can appear aligned in the middle even when the attachment points disagree. Sampling 4–10% inward recovered more of these cases. We compared several intervals using benchmark feedback.

## What did the network learn?

The table gives mean absolute error on 60 healthy validation photos. Width is measured at a long image edge of 320 pixels. Pairs show seeds 42 and 7.

| Training | Width error | Coverage error |
|---|---:|---:|
| Correct pairs | 0.811 / 0.799 | 0.084 / 0.084 |
| Shuffled pairs | 18.656 / 17.584 | 0.539 / 0.443 |

The correctly trained model recovered 13 more logical hits per run than the shuffled version using the same near-end checks. This supports a contribution from the learned color relationship. The other rules still explain a large part of the final result.

## Why the pooled result is so high

The benchmark labels the whole photo on 12 short assemblies and two absent assemblies. Those 14 images contain 2,867,200 annotated pixels at the working resolution. We use a full-frame warning when no bodies are found or the distance between two bodies falls below twice the healthy minimum minus the training median. The limits were 122.26 / 123.13 pixels. This is an engineered convention for this benchmark. The local-only control keeps the earlier prediction on those cases.

| Cumulative check or control | Logical hits of 108 | Logical Dice | Mean logical Dice per defective photo |
|---|---:|---:|---:|
| Previous | 28 / 30 | 22.872 / 25.578% | 14.515 / 15.063% |
| Spacing and absence | 35 / 35 | 77.184 / 77.121% | 24.734 / 24.714% |
| Add expected width | 47 / 47 | 79.248 / 79.184% | 31.078 / 31.048% |
| Add expected coverage | 72 / 72 | 84.684 / 84.613% | 50.963 / 50.892% |
| Add alignment | 90 / 90 | 86.187 / 86.120% | 58.467 / 58.411% |
| Move alignment nearer the ends | 97 / 98 | 87.156 / 87.043% | 62.421 / 62.370% |
| Near ends with shuffled targets | 84 / 85 | 85.289 / 85.171% | 54.616 / 54.577% |
| Near ends without full-frame overrides | 90 / 93 | 43.164 / 45.214% | 52.201 / 52.718% |

## Keep specific warnings

The near-end rule displaced two earlier physical hits in each run. One was a surface warning and one was a warning on a single body. We first kept an existing surface warning when there was no body warning. We then also kept a body warning if it covered more than half of exactly one detected body. The full-frame rule still takes priority. Both safeguards preserved the logical results above.

| Connector method | Physical hits of 85 | Structural Dice | Mean structural Dice per damaged photo | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 47 / 46 | 38.625 / 38.871% | 25.624 / 26.338% | 25.998 / 28.371% |
| Near ends | 50 / 50 | 32.531 / 32.423% | 24.182 / 24.664% | 82.465 / 82.341% |
| Preserve surface warnings | 51 / 51 | 35.808 / 35.923% | 26.120 / 26.848% | 83.205 / 83.159% |
| Also preserve single-body warnings | **52 / 52** | **38.653 / 38.765%** | **27.231 / 27.961%** | **83.446 / 83.401%** |

The final version retained all earlier hits. Healthy alarms stayed at 3 / 4 of 119. Structural Dice barely changed and remains well below 85%. The first run's 11 remaining logical misses were concentrated in photos 000 and 002–011. These defects cover only 90 to 1,210 pixels each. The model still needs to check individual attachment details.

Including the four unchanged products gives **417 / 417 of 561 logical hits**, **200 / 208 of 432 physical hits** and **40 / 34 healthy alarms out of 575** for the standalone experiment. The main inspector is unchanged. The network weights and calibration came from healthy examples, but development used test failures, including the choice of alignment windows and warning priority. A blind test is still needed.

## Reproduction

The [complete report](shared_patch_relation_results.txt) includes the four inactive collections, both training seeds, control predictions and gains and losses. The final rows use the name `specific`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_MMAP_THRESHOLD_=8388608
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_relation \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_relation_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_relation tests.test_shared_patch_body
```

Fresh training reproduced all 72 connector rows from a replay using separately generated body and surface predictions. A separate OpenCV recount matched hits, pooled Dice and mean Dice for every row using the same relationship model. All 70 lines shared with the run before adding the single-body safeguard were unchanged.
