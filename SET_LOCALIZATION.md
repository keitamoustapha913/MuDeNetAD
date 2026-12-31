# Do normal set relationships locate real defects?

The [unordered crop study](SET_DEPENDENCE.md) measured how strongly features were related within healthy photographs. Here we refit the landmark detector with seed 7 on the full healthy training collection, learn the relationship model on all normal training sets and use separate healthy validation photographs to decide which relationships to enforce. Each model trains from scratch on each collection using the same settings. The existing five-product detector is a separate baseline.

## Which constraint can make a prediction?

For the first output we take the most frequent training count above 0.5. We retain it only when the count is between zero and the total and **every** validation image has that count. At prediction time we mark all members of the overrepresented group. For the other output we require all items in every validation image to agree, with both classes present across validation. If they disagree at inspection, we mark the minority group, or both sides of a tie. The outline is a disk at each flagged landmark with a shared radius derived from training spacing.

The full view uses all three scales. The core uses two inner scales while holding the final disk radius fixed. The detail control keeps only the absolute local brightness residual summaries. It removes direct color features, but shared lighting or matching background texture can still influence the score.

## First observations

The two full-crop bottle fits passed both checks on 54 healthy validation photos each. They overlapped 52 and 40 of 142 logical defects at network seeds 42 and 7. Pooled logical Dice was 35.48% and 32.65% with zero healthy test alarms. The core fits reached 36.66% and 40.63% with no healthy test alarms. The detail fits reached 23.84% and 22.19%, each alerting on one healthy bottle. High normal agreement alone is insufficient to identify every mismatch or to outline the affected region.

The full breakfast view had count errors on one and four of 62 validation boxes, so it declined to enforce the count in both runs. Both core fits reproduced the count on all 62. The standalone masks overlapped 13 and 12 of 83 logical test defects and flagged one healthy box each. The 71-photo internal split in the earlier study and this validation set give different evidence about the stability of the learned identity.

## Allowing more than two variants

The [categorical comparison](set_variants.py) trains a separate shared classifier over two to six candidate classes. The loss is the average entropy of each photograph's mean class distribution minus the entropy of the overall mean distribution. This rewards within-photo agreement and discourages predicting one class everywhere. We select the fit with the greatest validation class entropy among nonconstant fits with no disagreement on validation. Ties favor a smaller output layer. The number of active classes may be smaller than the layer width.

The comparison keeps the binary inventory constraint fixed and compares inventory alone, a two-class agreement head and the selected head. The binary agreement control here uses the same entropy loss as the selected head. The earlier two-output dependence model uses a different loss. All comparisons are retrospective and the new inspector remains experimental.

Run `python -B -m set_localization` or `python -B -m set_variants_check` with the collection directories as arguments. The programs report one JSON line per collection. A declined constraint makes no predictions. An empty standalone mask on a defective image is counted as a miss.
