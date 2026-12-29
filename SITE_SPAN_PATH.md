# Learning continuity between two supports

The [previous detector](SITE_EXPANSION.md) missed the same 11 logical connector defects in both runs. Two correctly positioned ends can still have a broken connection. The old position comparison needs a path that reaches both ends, and the missing-link check deliberately leaves fragmented material alone. A partial connection can therefore escape both checks.

## What the detector learns

The optional span path check runs when discovery selects paired supports and the previous prediction is empty. We use the learned orientation and positions to find the intervening strip. From the visible fragments we estimate the dominant color after removing brightness. This gives a mask of similar material along the path.

At each column we measure thickness, the change in center position across nearby columns and the departure from a straight line between those neighbors. Positions are interpolated across gaps, where the thickness stays zero. All three measurements are scaled by the learned normal width.

We train a small neural network to distinguish healthy profiles from simulated thinning, overlaps and lateral shifts. We also try a direct check against the healthy thickness and position ranges. Both methods set limits using only healthy training and validation photos. A wider exclusion zone for position changes near the supports removed a false alarm seen with a narrower margin. This margin, color projection cutoff, simulated perturbations and conversion from flagged columns to a mask are engineered. Test failures influenced the design.

## Results on 312 connector photos

Each pair lists seeds 42 and 7. A miss means zero intersection with the annotated area.

| Check | Mean logical Dice | Logical misses out of 108 | Mean structural Dice | Structural misses out of 85 |
|---|---:|---:|---:|---:|
| Previous | 76.442 / 76.343% | 11 / 11 | 47.429 / 46.980% | 31 / 32 |
| Thickness only | 83.866 / 83.766% | 1 / 1 | 50.935 / 50.482% | 22 / 23 |
| Direct thickness and shift | 84.467 / 84.367% | 0 / 0 | 51.299 / 50.846% | 21 / 22 |
| Neural | 84.457 / 84.358% | 0 / 0 | 50.992 / 51.220% | 22 / 22 |
| Both | 84.466 / 84.358% | 0 / 0 | 51.981 / 52.209% | 20 / 20 |

The direct check recovered logical photo 007 because the center jumped even though the width remained close to normal. The neural check also recovered 007. Both methods found all 11 logical misses. Their structural detections differed. For example, the neural method alone recovered 008 and the direct method alone recovered 041. Combining them produced no alarms on the 119 healthy photos in either run.

Zero complete logical misses still leaves localization errors. Three logical photos per run scored below 50% Dice. On photo 057 the predicted area achieved just 21.20% Dice. In both runs, 20 damaged photos remained completely missed.

## Verification

Fresh fits of the new classifier on the previously discovered supports reproduced all weights. The integrated methods matched the exploratory masks on all 312 photos at both seeds. Fresh end-to-end runs with both checks then reproduced all [624 per-photo pixel counts](site_span_path_counts.csv). These are retrospective results on the same benchmark.

Run the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction) with the connector root. Omit the later `--aligned-support` option. Use `--span-path both`, `--span-path learned` or `--span-path direct`. Omit that option for the previous model.
