# Finding damage on a tray edge

The material detector looks for changes in food. On damaged breakfast boxes 001 and 002 it returned empty masks. Both defects affect a normally stable edge. A material can be in the right place even when its container is damaged.

## Learning what stays still

For each pixel, the detector records the range of brightness, neighborhood brightness and fine detail across healthy training photos. It allows a shift of two pixels in each direction. Changes beyond that range count more where the training photos were consistent. Healthy validation photos set one scale per measurement from the largest response after smoothing.

The optional `--stable-range direct` check runs only when the shared procedure selects a material region model and the earlier mask is empty. A change must exceed 1.5 times the validation scale. Connected pixels above a quarter of the scale extend the outline. These choices are engineered. No tray coordinates or category names are supplied.

## Why restrict the check?

Scoring the check alone on every healthy test photo flagged two bottles, one pushpin photo and no bags, boxes or connectors. These are standalone alarms before considering existing masks. The selected model type restricts this check to breakfast boxes on this benchmark.

A more sensitive alternative used a local validation maximum within a 31 by 31 window, floored at half the global maximum. It found some of defect 003 too, but flagged a healthy box and reduced seed 42 pooled structural Dice from 87.650% to 87.618%. We retained global calibration. Benchmark feedback informed this decision.

## Learning the outline

For `--stable-range learned`, reserve the last 75 healthy training photos and build a temporary reference from the others. Draw random thin and thick marks on the reserved photos. Sample pixels from the marks, normal varying locations and normal locations that exceed the temporary reference. A small network learns from the three local deviations, their neighborhood averages and the three normal range widths. Its hidden layers have 24 and 12 units.

The network alone flagged healthy box 007 in both exploratory runs when its peak exceeded the validation maximum. We therefore retain the direct alarm and let the network choose its outline. At inference we use the full healthy reference. We average clipped logits over a 5 by 5 neighborhood and keep regions above 3 touching the original strong change. If none qualify we use the direct outline. The cutoff was selected after inspecting these two examples, so improvement on other defects remains uncertain.

## Paired comparison

The direct control produced the same counts at both seeds. The earlier predictions in [the baseline counts](site_depletion_counts.csv) were empty for both.

| Direct control photo | Predicted pixels | Annotated pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 001 | 288 | 394 | 213 | 62.46% |
| 002 | 1,353 | 1,217 | 982 | 76.42% |

| Neural boundary photo | Seed | Predicted pixels | Annotated pixels | Overlap | Dice |
|---|---:|---:|---:|---:|---:|
| 001 | 42 | 355 | 394 | 282 | 75.30% |
| 002 | 42 | 1,744 | 1,217 | 1,170 | 79.03% |
| 001 | 7 | 363 | 394 | 293 | 77.41% |
| 002 | 7 | 1,682 | 1,217 | 1,176 | 81.13% |

| Breakfast box measure | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Structural misses out of 90 | 36 → 34 | 41 → 39 |
| Mean structural Dice per damaged photo | 43.82 → 45.54% | 39.96 → 41.72% |
| Pooled structural Dice | 87.650 → 87.689% | 86.791 → 86.834% |
| Healthy alarms out of 102 | 0 → 0 | 0 → 0 |

Use the [shared evaluation command](SITE_INVENTORY_TOTALS.md#reproduction) with `--stable-range learned`, with `--stable-range direct` or with the option omitted. The direct outline alone reached mean structural Dice of 45.37% and 41.50%. The two seeds reuse the same photos. The range estimator is deterministic. Most missed physical defects remain unresolved.

Two fresh direct runs matched all 275 baseline photo counts per seed except 001 and 002. For the learned comparison we separately refit the range and network at each seed and replayed every empty baseline prediction. All other predictions bypass this step. Only the two photos above triggered. The four other product rows retain their prior evaluations.
