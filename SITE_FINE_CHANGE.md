# Finding a crack when the contents look normal

Two damaged breakfast boxes, 000 and 003, had empty predictions after the [stable range check](SITE_STABLE_RANGE.md). A thin crack crosses a divider. It barely changes the contents, and a normal edge elsewhere in the image can produce a stronger response.

## Learning when to raise an alarm

The optional `--fine-change` model learns from the 351 healthy training boxes. It subtracts a slightly blurred grayscale image to isolate fine detail. At each position it measures departures from the usual detail in units of the training standard deviation plus one. It averages this signal over three by three pixels and allows ten pixels of movement when looking up the largest healthy response nearby.

We add synthetic marks to the last 60 training photos. A small network learns from ordinary pixels, naturally sharp pixels and marked pixels. It sees the detail strength, the nearby healthy maximum, the excess over that maximum and local averages of strength and excess at three scales. The network supplies the scores for both the alarm and the outline. No divider coordinates are supplied.

For each of 62 healthy validation photos we compare against the training reference and the other 61 photos. Keeping the two largest responses per location lets us exclude the current photo without losing a tied maximum. We use twice the 95th percentile of the resulting peak scores, with a floor of one. At inference we include all healthy reference photos. A peak above the limit triggers a mask of connected scores above one. The scores are smoothed logits, not calibrated probabilities.

## Controls and limitations

A first network using five measures of sharpness and direction gave higher scores to healthy edges than to the two cracks. A simpler non-neural control summed positive excess above two within connected regions of the final detail representation. A sum above 20 separated the two cracks from healthy boxes in the replay. Extending those regions through detail strength above one gave 61.4% and 73.3% Dice. The network improved both outlines at both seeds. These two examples do not establish a general advantage for neural alarms.

Applying the new network instead of the earlier tray check to damage 002 reduced Dice to about 52% in both runs. We preserve earlier masks and run the new check only on empty predictions from the material region model. The neighborhood sizes, synthetic edits, calibration rule and outline cutoff were developed with benchmark feedback. The neural network still relies on engineered inputs and a selected model type.

## Paired replay

We refit the network at each seed and scored every remaining empty prediction on the 275 test photos, including 102 healthy boxes. The two rows per seed below were the only changes. All logical results and the other four products retain the preceding counts. The earlier [per-photo counts](site_depletion_counts.csv) plus the [two previous changes](SITE_STABLE_RANGE.md#paired-comparison) give the baseline.

| Seed | Alarm limit | Photo | Predicted | Annotated | Overlap | Dice |
|---|---:|---|---:|---:|---:|---:|
| 42 | 82.35 | 000 | 316 | 352 | 270 | 80.84% |
| 42 | 82.35 | 003 | 332 | 363 | 267 | 76.83% |
| 7 | 73.04 | 000 | 424 | 352 | 281 | 72.42% |
| 7 | 73.04 | 003 | 345 | 363 | 271 | 76.55% |

| Breakfast box measurement | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Structural misses out of 90 | 34 → 32 | 39 → 37 |
| Mean structural Dice per photo | 45.54 → 47.29% | 41.72 → 43.38% |
| Pooled structural Dice | 87.689 → 87.708% | 86.834 → 86.850% |
| Healthy alarms out of 102 | 0 → 0 | 0 → 0 |

Use the [shared evaluation command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--fine-change` for the comparison.

## Transfer check

At seed 42 we also fit the same fine detail detector separately on each of the other products and applied it alone to healthy test photos. It flagged 7 of 94 bottles, 4 of 122 bags, 5 of 138 pushpin photos and 0 of 119 connectors. These are standalone warnings before the shared procedure selects a model. They explain why the current experiment does not enable this check across all model types. This check alone is not evidence that the learned decision generalizes.

The [five-product sampling comparison](SITE_FINE_TRANSFER.md) measures the network on all test photos without restricting it to one model type. Holding back healthy examples from the training maximum reduced false alarms but lost useful detections.
