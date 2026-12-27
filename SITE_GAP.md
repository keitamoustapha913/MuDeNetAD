# What if there is no continuous path to measure?

The [path prediction experiment](SITE_PAIR.md) missed 22 of 108 logical connector defects in each run. Some of these photos show a break or an absent wire. A model that needs a path spanning the supports cannot compare the two ends reliably here. Other missed examples contain multiple wires or incompatible supports. This experiment targets continuity only.

## Learning from good photos

Run the same support discovery on each training collection. Only connectors qualified. Use connected spans covering at least 90% of the space between supports to generate approximate foreground and background examples. Require qualifying spans on at least 80% of training photos. A small neural classifier learns from equal numbers of foreground and background pixel colors. A control uses the original color threshold directly. Both discard isolated pixels.

The simple version measures the longest run of empty columns relative to the available length. It interpolates the path through the break and uses the observed thickness to draw its outline. If the entire span is empty, the prediction covers the area between the two supports.

The revised version discounts gaps near the supports by one observed thickness because the support edges can obscure an intact connection. It also checks for two long, disconnected pieces whose ends overlap horizontally. In that case it outlines the overlap. These are engineered assumptions. The classifier learns colors, while the decision to check continuity is still manual.

Each version uses the largest score on normal validation images as its cutoff. It fills only blank predictions from the previous experiment. The prior path check requires both training starts to agree, so the two results share that decision.

## Connector results

Values show seeds 42 and 7. A complete miss means zero overlap with the annotated defect.

| Measure | Previous | Simple gaps | Revised gaps | Revised with direct color threshold |
|---|---:|---:|---:|---:|
| Logical Dice (%) | 80.005 / 79.844 | 80.286 / 80.115 | 80.286 / 80.125 | 80.282 / 80.120 |
| Mean logical Dice per image (%) | 44.50 / 44.39 | 50.40 / 50.26 | 50.40 / 50.99 | 51.13 / 51.01 |
| Logical misses out of 108 | 22 / 22 | 12 / 12 | 12 / 11 | 11 / 11 |
| Structural misses out of 85 | 52 / 52 | 44 / 42 | 42 / 40 | 41 / 40 |
| False alarms out of 119 | 4 / 4 | 5 / 5 | 5 / 4 | 6 / 6 |

The simpler color control recovered at least as many defects, with more false alarms. The evidence supports checking continuity. It does not establish a general advantage for the neural classifier. Connector structural Dice remains low at 38.36% / 39.34%, and combined Dice is 77.22% / 77.13%.

Across all five products the revised classifier reduced logical misses from 69 / 67 to 59 / 56 and structural misses from 271 / 262 to 261 / 250. Pooled logical Dice reached 75.94% / 75.89%, structural Dice 49.82% / 51.53% and combined Dice 73.60% / 73.75%. These results concern the experimental pipeline only. We examined benchmark failures to develop the correction, so the comparison is retrospective.

## Reproduction

Run `python -m normal_parts.site_gap_check` with the five product directories as positional arguments. Repeat with `--simple` for the empty-column comparison. Run `python -m normal_parts.site_gap_results` to audit the saved counts. The live `normal_parts.site_gap.inspect` function takes normal training and validation images, test images, prior masks and a seed.

A separate replay refitted the classifier for both seeds and checked all 312 connector photos per seed. It used placeholder masks matching the prior blank or occupied status, verified that occupied masks passed through unchanged, and recomputed the pixel counts for every previously blank photo from the live masks and annotations. All matched. This check covers the new stage only.
