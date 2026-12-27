# Which normal highlights should set the warning threshold?

The [learned context experiment](HIGHLIGHT_CONTEXT.md) lost two detections on a repeat with fresh starts. The early cutoff was calculated from every normal validation photo, including reflections that the later context check would reject. Those reflections can suppress genuine warnings on different surfaces.

## Change in training and inference

We kept the profile and context networks fixed within each comparison. We measured the strongest window on each normal validation photo and evaluated its surroundings with the two learned context classifiers. We set the new cutoff to the maximum strength among windows passing both context classifiers. The experiment retains the original cutoff as a control.

With starts 1042 and 1007, nine normal breakfast-box windows passed the context test. The cutoff fell from 666.73 to 85.90. The other pair, 1013 and 1031, accepted 19 windows and moved from 143.43 to 67.68. Box 006 scored 442.20 and 359.24. Box 022 scored 662.84 and 410.01. The first cutoff had suppressed both detections before their surroundings were evaluated.

## Two safeguards

One screw-bag pair accepted no normal validation windows. Using zero as the maximum in an empty set let through two false alarms. When either pair has no qualifying example we fall back to the original cutoffs for both pairs.

The new thresholds can also let through weak context decisions. For instance, the two minimum context scores on breakfast box 019 were 0.02 and 0.09. The proposed mask marked 9,206 pixels without hitting the defect. We compare three context cutoffs of zero, log(2) and log(4), retaining log(2) as an experimental setting. These scores are logits from the sampling task and are not calibrated defect probabilities.

The method still requires both pairs to exceed their cutoffs and their masks to overlap. The primary pair supplies the outline. We designed the safeguards after examining these benchmark results. All fits use normal photos and simulated highlights. This retrospective test cannot establish blind generalization.

## Results

Each row uses the same fresh screw-bag predictions. Set A uses starts 42, 7, 13 and 31. Set B uses 1042, 1007, 1013 and 1031. Both sets were refitted separately on every product. The previously saved counts for the original paired decision reproduced for both sets across all five products.

| Set | Calibration and context cutoff | Structural Dice | Complete physical misses | Good photos with alarms | Pooled goals passed |
|---|---|---:|---:|---:|---:|
| A | Before filtering, zero | 86.778% | 54 | 12 | 15 |
| A | After filtering, zero | 86.367% | 54 | 13 | 14 |
| A | After filtering, fallback and log(2) | 86.778% | 54 | 12 | 15 |
| A | After filtering, fallback and log(4) | 86.658% | 55 | 12 | 15 |
| B | Before filtering, zero | 86.614% | 56 | 12 | 15 |
| B | After filtering, zero | 85.987% | 53 | 14 | 14 |
| B | After filtering, fallback and zero | 86.642% | 53 | 12 | 15 |
| B | After filtering, fallback and log(2) | 86.814% | 53 | 12 | 15 |
| B | After filtering, fallback and log(4) | 86.650% | 55 | 12 | 15 |

Both selected runs retained the partial recoveries on 006 and 022. Only set B recovered 015, covering 4,421 of 6,383 marked pixels with 7,756 predicted. Set A's second pair rejected that proposal on context. The mean structural scores per damaged image were 67.220% and 67.357%. On the first screw-bag comparison, pooled structural Dice was 86.850% and 86.886%. All four combinations retained the 15 pooled goals and some overlap on every logical case. The results are still sensitive to initialization and the benchmark was used for development.

The experiment replaces the old surface contrast rule with a learned context decision. Profile sampling, color-based outlines, agreement and the choice of a score cutoff remain engineered. The full pipeline is not yet a unified neural model.

## Reproduction

The experimental entry point is `normal_parts.context_calibration.CalibratedInspector`. It runs only if the inspector preceding the reflection stage is silent. The first command verifies the archive against the earlier paired controls and reports the comparisons. The second runs the relevant tests. The final commands regenerate both sets of reflection fits and replay the recorded decisions with the earlier predictions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.context_calibration_results
python -m unittest tests.test_context_calibration tests.test_highlight_context tests.test_glint tests.test_luster tests.test_scale_coherence tests.test_companion tests.test_local_hollow tests.test_path_shift tests.test_filament tests.test_attachment_extent
out=$(mktemp -d)
python -m normal_parts.context_calibration_check "$out" .artifacts/cross/breakfast_box .artifacts/five/splicing_connectors ~/Downloads/juice_bottle .artifacts/five/pushpins .artifacts/cross/screw_bag
python -m normal_parts.context_calibration_results "$out"
```
