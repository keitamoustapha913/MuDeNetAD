# Predicting color and ordinary variation

The [shuffled color classifier](SITE_COLOR_PAIR.md) found the red mark on bottle 009 with two training starts and missed it with a third. The nearest healthy color distance on this mark was 51.42 against a limit of 50.94. That narrow gap made the result sensitive to how much weight the classifier assigned to an unusual combination.

## Learning from healthy patches

The new network predicts what the center should look like and how much it normally varies. We train a separate fit for each collection with the same procedure. Each input describes the ring color, variation in the ring, fine texture inside the patch, position and scale. The mean center color is a target. This is a context prediction task with access to local texture, so the center is not fully hidden.

We predict the change in mean brightness, blue minus green and red minus green relative to the ring. For each change, the model learns a mean and a variance by minimizing Gaussian negative log likelihood. A given difference carries more weight when the predicted variation is small.

We multiply the root mean squared standardized error by the distance to ordinary center and ring colors. We keep the earlier five-fold neighbor distances and healthy validation split. Each network uses its own maximum healthy score. A warning requires the same patch to exceed all three networks' limits. We outline the patch with the highest minimum ratio. Sampling, distance, agreement and outlining still use engineered rules.

This experiment replaces the shuffled classifier at the same decision point. Both alternatives receive the same incoming masks from the paired edge stage. Neither can overwrite an earlier warning.

## Real photos

We inspected all 575 healthy photos and the union of defective photos left unmarked in either incoming replay. For each starting seed we trained three networks with consecutive seeds. The five groups started at 42, 7, 13, 23 and 37. Every group found bottle 009, marking 335 pixels with 334 correct out of 379 annotated pixels, or **93.56% Dice**. No group added any other warnings. All 15 pooled targets remain unchanged for the two main replays. The three extra groups test this stage alone.

This is evidence of improved consistency on one example. The additional runs reuse the same images and incoming decisions. We inspected benchmark failures when choosing the approach. A blind test is still needed.

## Simulated discoloration

We added one translucent polygon to each healthy test photo with random seed 59. Each polygon has 12 vertices, a variable radius, a random color and varying opacity. We ran each check in isolation on the same images, counting misses as zero. Each cell gives seeds 42 and 7.

| Method | Mean Dice (%) | Any overlap out of 575 |
|---|---:|---:|
| Shuffled color classifier | 38.26 / 41.39 | 247 / 265 |
| One predictive network | 53.93 / 53.37 | 360 / 356 |
| Three networks agreeing | 53.69 / 52.23 | 358 / 349 |

The agreement rule costs two and seven simulated detections. With the three additional starting seeds the agreed predictions averaged 53.85%, 54.56% and 54.17% Dice. These simulations probe sensitivity to artificial discoloration. They do not measure performance on real irregular damage.

A fresh fit from the source photographs reproduced the table for starts 42 and 7. The single network added one healthy breakfast box alarm for seed 42. The three-network rule removed it. The simulation improvement was uneven across products.

| Product | Shuffled classifier Dice (%) | Three agreeing networks Dice (%) |
|---|---:|---:|
| Juice bottle | 42.28 / 47.45 | 64.13 / 62.18 |
| Breakfast box | 37.91 / 39.61 | 39.71 / 35.00 |
| Screw bag | 30.87 / 38.76 | 65.15 / 65.65 |
| Pushpins | 54.47 / 55.39 | 62.83 / 62.31 |
| Splicing connectors | 24.18 / 24.59 | 35.09 / 33.66 |

## What still limits the detector?

For diagnosis only, we compared patch centers with the manual annotations on the remaining physical misses. We also tried each center inside the annotated damage and measured the best outline available from that restricted set.

| Diagnostic | Seed 42 | Seed 7 |
|---|---:|---:|
| Complete physical misses | 33 | 35 |
| At least one proposed center inside damage | 17 | 18 |
| Highest scoring center inside damage | 5 | 7 |
| Best outline from an inside center reaches 50% Dice | 10 | 11 |
| Best outline from an inside center reaches 85% Dice | 0 | 1 |

A lower alarm limit alone cannot solve the problems with region placement and outlining. This diagnostic includes one existing nonempty warning per run that the new fallback cannot change. A center outside the annotated region can still produce some overlap.

### Exploratory outline test

We tried a separate convolutional network on 890 training crops centered inside artificial marks across all five products. It received color, differences from the center and local average, and relative coordinates. With the same accepted peaks, simulated mean Dice rose to 57.12% and 55.12%. The number of simulated marks with any overlap fell to 356 and 346. On the real bottle mark the outline deteriorated to 45.93% and 72.39%. We discarded this in-memory prototype. The commands below use the original connected color outline.

## Reproduction

Use the original directory order to reproduce the simulated marks. The first command compares the real alternatives. The second reports the shuffled model, one predictive network and three agreeing networks, in that order.

```bash
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --color-prediction
python -m normal_parts.site_color_prediction_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --seeds 42 7 13 23 37
python -m unittest tests.test_site_color_prediction tests.test_site_color_pair
```
