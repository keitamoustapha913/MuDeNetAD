# Recovering an empty prediction with complementary evidence

The [edge classifier](CONTEXT_WEAVE_EDGE.md) cannot fix a completely empty prediction. All 15 remaining physical misses were empty. We searched earlier experiments for evidence on these cases. On connector 044 the [local appearance detector](LOCAL_OUTLINE.md) and a [neural line detector](CONTEXT_STREAK.md) each found some correct pixels. This motivated a check across all five products.

## Method

The [optional fallback](context_rescue.py) retains any nonempty prior. On a clear photo it examines local deviations in color, contrast and texture relative to healthy images at each position. The local detector calibrates against nearby validation peaks. A separate network learns from synthetic bright or dark strips applied to profiles of edges from healthy photographs. It estimates the presence and extent of an unusual band. Both the unweighted score and a score weighted by the square root of relative line length can propose a band.

We keep the local outline if either neural proposal intersects it. None of the product names, test labels or defect locations enter this decision. The decision rule is hand-designed and the detector pairing was selected after inspecting benchmark misses.

## Five-product replay

We refitted the local model on each product and trained the edge model twice using seed pairs 42 and 7, then 13 and 29. The [runner](context_rescue_check.py) checks all local predictions against earlier counts. It measures the intersections on photos with local warnings. The [report](context_rescue_report.py) verifies the original edge proposal counts on those photos and applies the fallback to the archived five-product results. Both runs gave the same changes to empty predictions.

| Requirement for adding a local outline | Physical overlaps / 432 | Healthy alarms / 575 | Structural Dice | Mean structural Dice | Targets passed |
|---|---:|---:|---:|---:|---:|
| No additions | 417 | 0 | 88.703% | 75.551% | 15 |
| Local warning alone | 418 | 28 | 88.556% | 75.707% | 13 |
| Overlap with neighbor-distance warning | 417 | 0 | 88.703% | 75.551% | 15 |
| Neural warning anywhere on photo | 418 | 0 | 88.708% | 75.707% | 15 |
| Neural warning overlapping local outline | 418 | 0 | 88.708% | 75.707% | 15 |

The two neural scoring variants proposed the same 297-pixel band on connector 044. It covered 124 of 438 annotated pixels. The two detectors shared 90 predicted pixels including 70 correct ones. Keeping the full local outline gave 249 correct pixels out of 301 predicted, or 67.39% Dice. This single case explains the gain. The comparison does not establish an incremental benefit from requiring intersection over photo confirmation.

## Combining with earlier trimming

We also verified that the [conservative neural trim](CONTEXT_WEAVE_EDGE.md) preserved empty-mask eligibility on all 1,568 photographs. Applying both optional reviews gave 94.053% logical, 88.733% structural and 93.517% combined pooled Dice, with 75.765% mean physical Dice. All 15 targets passed. There were 561 logical and 418 physical overlaps and no healthy alarms. This is a retrospective count replay with fixed upstream predictions. Fourteen physical misses remain, including three connectors. The earlier hybrid detector remains unchanged.

## Reproduction

Run from the root with the vision environment active. The report lists the method, seed-pair index, physical overlaps, healthy alarms, pooled and mean structural Dice, combined Dice, targets passed, changes and up to three examples.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_rescue_check "$i" "${roots[i]}" | cmp - "context_rescue_$i.txt" || exit 1
done
python -B -m context_rescue_report
python -B -m unittest tests.test_context_rescue tests.test_context_streak tests.test_context_weave_edge
```
