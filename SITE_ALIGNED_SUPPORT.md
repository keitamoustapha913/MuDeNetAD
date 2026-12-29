# Learning where a surface detail belongs

After the [wire continuity check](SITE_SPAN_PATH.md), both runs still missed the same 20 damaged connector photos. Many showed a chipped edge or a damaged transparent housing. A connector can move and rotate between photos. Comparing the same pixel coordinates in every photo would confuse motion with damage.

## How the check learns

The optional `--aligned-support` check uses the paired supports discovered in healthy photos. It reflects one side so that the facing edges line up. The height groups, depth, spacing, orientation and strongest color contrast come from the normal examples. For each group we align up to 50 healthy crops by translation and rotation and average them into a reference.

We learn the usual appearance at each location in the aligned crop. Each patch describes color, color variation and fine detail at two scales. A classifier learns to distinguish a patch paired with the right location statistics from a randomly reassigned patch. This gives it a training task without damaged examples or human component labels.

We smooth its scores and accumulate the excess above a healthy threshold over connected areas. The threshold is the 95th percentile of per-photo healthy peak scores. The final area score must exceed 2.5 times the largest healthy accumulation. We map accepted pixels back to the original photograph and preserve any earlier warning.

## A damaged edge can bias alignment

On structural photo 018 a damaged edge displaced the crop. We added a horizontal search that caps the contribution of any one pixel to the alignment error. The search applies a correction for shifts larger than one pixel. Healthy crops needed at most a one-pixel adjustment. On 018 the search indicated nine and ten pixels of displacement. Dice on that photo rose from 18.0% and 16.0% to 88.1% and 87.2%.

## Paired connector results

Each pair lists seeds 42 and 7. Mean Dice gives every damaged photo equal weight.

| Method | Pooled structural Dice | Mean structural Dice | Complete misses out of 85 | Healthy alarms out of 119 |
|---|---:|---:|---:|---:|
| Previous | 85.862 / 85.641% | 51.981 / 52.209% | 20 / 20 | 0 / 0 |
| Neural without shift correction | 86.025 / 85.728% | 58.855 / 59.037% | 10 / 10 | 0 / 0 |
| Largest standardized deviation with shift correction | 86.329 / 86.119% | 59.197 / 59.353% | 10 / 11 | 1 / 0 |
| Neural with shift correction, unscaled healthy maximum | 86.455 / 86.151% | 60.178 / 60.161% | 8 / 9 | 2 / 3 |
| Neural with shift correction, 2.5 times healthy maximum | 86.451 / 86.211% | 59.680 / 59.875% | 10 / 10 | 0 / 0 |

Raising the threshold traded two and one additional detections for zero healthy alarms. The final version recovered structural photos 014, 015, 018, 020, 021, 022, 032, 036, 037 and 044. Logical predictions were unchanged. On photo 022 the model found only 349 and 379 of 2,308 annotated pixels. Small wire defects and transparent surfaces still cause misses.

We chose the alignment method, features, cutoff and processing order with benchmark feedback. The neural comparison improved on the simple deviation check by less than one percentage point of mean Dice in both runs. These results do not establish blind generalization.

## Verification

Refitting on the same discovered supports reproduced all classifier weights and masks. Fresh complete runs matched the predicted area, annotated area and intersection for [all 624 evaluations](site_aligned_support_counts.csv). Run the [shared command](SITE_INVENTORY_TOTALS.md#reproduction) on the connector root, omitting `--aligned-support` for the preceding comparison.
