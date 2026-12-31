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

## How much can better outlines alone recover?

The [coverage calculation](set_coverage.py) gives every alerted photograph its perfect reference mask, including cases where the original prediction missed the marked area entirely. It also clears every healthy false alarm. Photographs with empty predictions stay empty. If the total annotated area is A and the annotated area on alerted photos is B, the greatest possible pooled Dice under this restriction is 2B/(A+B). Any imperfect outline can only reduce that score. This is an upper bound using annotations for analysis.

On the core bottle view, ordinary binary dependence reached 36.66% and 40.63% Dice. Even perfect outlines on those alerts would reach only 63.8% and 69.9%. Changing the outline alone cannot meet the target. On breakfast boxes the corresponding limits were 42.9% and 42.8%. Both full connector fits alerted on 18 of 108 logical defects with no healthy alarms. Their 21.40% Dice had an upper bound of 36.9%. The screw-bag and pushpin checks declined all constraints at both seeds. None of the 30 binary configurations across five products, three views and two seeds could exceed 80% by refining the alerted photographs alone. See the [complete records](set_localization_results.txt). Run `python -B -m set_coverage set_localization_results.txt` to check the original binary runs.

## First categorical comparison on bottles

The [five-product records](set_variants_results.txt) include validation class sizes, disagreements and test metrics. The table shows pooled logical Dice. The inventory prediction is shared within a row. All three columns use the same disk projection.

| Seed | View | Inventory alone | Two classes | Selected model | Selected outputs | Defects with overlap | Healthy alarms |
|---|---|---:|---:|---:|---|---:|---:|
| 42 | Full | 12.71% | 12.71% | 42.24% | 3 | 68/142 | 1/94 |
| 42 | Core | 15.53% | 15.53% | 15.53% | Declined | 18/142 | 0/94 |
| 7 | Full | 15.76% | 36.56% | 36.56% | 2 | 47/142 | 1/94 |
| 7 | Core | 19.58% | 19.58% | 46.36% | 3 | 80/142 | 1/94 |

The two three-class selections each partitioned the validation set into groups of 14, 16 and 24. Equal sizes alone cannot establish equal membership or fruit identity. At seed 7 on the core view, the two-class agreement check failed validation and made no additions. Its three-class counterpart raised the overlap count from 21 to 80 and added a healthy alarm. Of all logical defect pixels, 26.08% were in unalerted images for that selected model. Its perfect-outline upper bound is 85.01%. Seed 42 declined every candidate on the same core view. The improvement is sensitive to initialization and does not justify replacing the live inspector.

## Categorical comparison across the other products

Of the remaining 16 fits (four collections, two views and two seeds), only the core connector view at seed 42 selected a categorical constraint. Its three validation classes had 20 images each. It overlapped 18 of 108 logical defects with 7.03% pooled Dice and zero healthy alarms. Neither seed learned a usable categorical constraint on boxes, bags or trays. The core box inventory alone touched 13 and 12 logical defects respectively with one healthy alarm each. Bags and trays produced empty masks in every variant.

Adding output classes could not repair the missing inventory signal. A visual check of the first four normal bags at seed 7 showed both landmarks falling on screw heads, leaving the other objects outside the sampled set. This motivates testing a second discovery method before changing the relationship loss.
