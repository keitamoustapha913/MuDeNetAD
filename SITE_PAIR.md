# Do the two attachment points predict the same path?

After the [material check](SITE_PRESENCE.md), connectors accounted for 48 / 49 of 95 / 94 complete logical misses. A connection can have familiar components and still join the wrong positions.

We reuse the [support discovery procedure](BRIDGE.md). It checks whether two separated areas of strong color and a connecting span can be measured consistently. The dominant axis comes from normal samples. Only connectors qualified. We could measure a path on 351 of 360 good training photos and 58 of 60 good validation photos. A photo without a measurable path retains the earlier prediction.

## Learning without attachment labels

We represent the observed path by 32 equally spaced measurements relative to the line between support centers. Each measurement is divided by the interpolated support height. Two small networks learn to predict all 32 values. Each receives one normalized attachment position, both support heights, the gap, the median color and estimated thickness of the span. Neither network receives the other attachment position as an explicit input. They share measurements derived from the same object.

The networks can learn a reversed ordering in a synthetic test. There is no supplied list of matching positions or number of sockets. Discovery still assumes a pair of separated supports and uses hand-designed color and shape rules. This is a partial step toward learning relationships.

We compare average path disagreement in normalized coordinates, reciprocal endpoint errors, error against the observed path, disagreement in pixels and disagreement divided by observed thickness. A control assigns the same normalized position at both ends and compares the two observed attachment positions directly. For each score we test whether it exceeds the maximum from good validation examples. We also compare single models with requiring agreement at both training starts. The predicted area lies between the two curves with a margin measured in multiples of the observed thickness.

## Results on the development benchmark

The comparison below fills only blank predictions. It uses a margin of two observed thicknesses and requires both networks trained from different starts to flag the photo. The paired columns report seeds 42 and 7 for the previous detector and outline. The shared alarm decision makes these runs dependent.

| Connector measure | Previous | Learned disagreement divided by thickness | Direct position comparison |
|---|---:|---:|---:|
| Pooled logical Dice (%) | 73.97 / 73.84 | 80.005 / 79.844 | 78.92 / 78.79 |
| Mean logical Dice per photo (%) | 25.46 / 25.09 | 44.50 / 44.39 | 45.49 / 45.12 |
| Complete logical misses out of 108 | 48 / 49 | 22 / 22 | 19 / 20 |
| False alarms out of 119 good photos | 3 / 3 | 4 / 4 | 10 / 10 |

The direct comparison recovered more defects but added seven false alarms. The learned comparison added one. Across all five products the learned comparison raised pooled logical Dice to 75.88% / 75.83% and combined Dice to 73.54% / 73.69%. Structural Dice fell from 50.63% / 52.35% to 49.78% / 51.49%. Leave this as an experiment. The connector logical target did not hold across both starts. We examined benchmark results to compare scores and margins, so this is a retrospective comparison.

Run `python -m normal_parts.site_pair_results` to replay the saved counts. Select score 4, both starts enabled and margin 2.0 for the learned comparison or score 5 for the direct comparison. To regenerate the counts, run `python -m normal_parts.site_pair_check` with the five dataset directories as positional arguments.
