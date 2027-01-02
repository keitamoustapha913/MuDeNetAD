# Predicting where a missing part belongs

The [thickness experiment](SHARED_THICK_PARTS.md) found part of 72 of 108 logical connector defects. It could compare two parts, but its relationship check gave no answer when only one remained. In the test set the detector returned exactly one part on 12 logical defects and five damaged products. Those 12 cases accounted for one third of the remaining logical misses.

## Teach the model by hiding a part

We repeat the healthy pair search on all five collections. Only connectors qualify. For these, we estimate the dominant direction between part centers from 96 healthy training photos. We use each member as the visible one in turn, giving 192 examples. We project the colored pixels into coordinates relative to the visible part and remove everything from the near edge of the hidden part onward.

The inputs are the remaining length of colorful material, three measurements of its sideways position and two dimensions of the visible part. A network with 32 hidden units predicts the center and dimensions of the missing colored region. Training uses squared error on standardized measurements. For a test photo with one detected part, the direction with greater color extent determines which way to look. Cases without enough remaining material keep the previous prediction. We require ten pixels beyond the visible part and at least 80% of the shortest training length. All other counts keep the previous prediction too.

A missing part can leave more material exposed than a training crop. A second training variant increases the measured length by zero, one quarter, one half, three quarters or all of the hidden part's depth, keeping its target unchanged. This perturbs the length feature alone. It does not render a new photograph.

## What did the comparison show?

Pairs show seeds 42 and 7. Position error is the average distance in half-resolution pixels on 120 artificially hidden ends from 60 healthy validation photos. A hit means at least one correct pixel on a defective photo.

| Method | Position error | Logical hits of 108 | Logical Dice | Mean logical Dice per photo | Structural Dice |
|---|---:|---:|---:|---:|---:|
| Previous pair model | — | 72 / 72 | 86.299 / 86.299% | 46.369 / 46.371% | 13.112 / 13.099% |
| Mean training box | 14.547 / 14.547 | 83 / 83 | 86.738 / 86.738% | 51.713 / 51.714% | 23.555 / 23.531% |
| Linear regression | 5.953 / 5.953 | 84 / 84 | 86.611 / 86.611% | 50.924 / 50.926% | 23.623 / 23.600% |
| Neural prediction | 6.422 / 6.826 | 84 / 84 | 86.613 / 86.577% | 50.839 / 50.842% | 23.117 / 23.223% |
| Extra length with shuffled targets | 15.021 / 15.586 | 84 / 83 | 86.688 / 86.682% | 51.421 / 51.270% | 23.007 / 22.292% |
| Extra length with correct targets | 10.111 / 10.203 | 84 / 84 | 87.044 / 87.128% | 52.982 / 53.253% | 24.407 / 24.311% |

Linear regression predicted artificial crops most accurately. Simulating exposure made these predictions worse but improved overlap on actual defects. Even shuffled predictions touched many defects, so hit count alone is weak evidence of a learned relationship. The correctly paired examples improved mean logical Dice over the matching shuffled control by 1.561 / 1.983 percentage points.

The exposure model recovered all 12 missing-end cases and five damaged products, with zero alarms on 119 healthy photos. Combined Dice rose from 82.441 / 82.437% to 83.565 / 83.636%. It still missed 24 logical and 64 physical defects. The box highlights a likely location without distinguishing an absent part from a broken one.

## Scope and reproduction

This standalone study uses engineered features and a two-part assumption. Inspection of benchmark failures informed the design, including the exposure experiment. A blind test is still needed. The main inspector is unchanged. For the other four products the report retains prior scores after checking healthy eligibility. For connectors it checks the appearance cache and replays the previous pair scores before evaluating completion.

The [saved report](shared_hidden_end_results.txt) uses the [prior columns](SHARED_THICK_PARTS.md#reproduce). Hidden rows give the number of validation targets, mean center distance and mean absolute dimension error. With the same caches, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_hidden_end_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_hidden_end_results.txt -
```
