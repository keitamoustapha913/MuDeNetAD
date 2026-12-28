# Which part of a rim changed color?

The [previous detector](SITE_SMOOTH_SPAN.md) missed a small discolored area in screw bag 016. In bag 072 it marked several components when only one looked unusual. Local texture alone did not identify which part was different.

## Learning from normal parts

We sample the discovered band around each candidate center at 128 angles. A small convolutional network sees brightness and two color differences averaged across the band. We train it on healthy examples and copies with two color channels shifted relative to green over randomly chosen arcs. Circular padding lets the network follow a change across the first and last sample.

We measure how far the whole rim's color lies from the healthy median in units of mean absolute deviation. The learned score multiplies that distance by the highest average neural response over 33 adjacent angles. It must exceed both the training 99.5th percentile and the validation maximum. We consider only positive-confidence centers and keep the strongest candidate.

If the mean response exceeds half, we mark the full rim. Otherwise we mark directions with probability at least half. We extend the learned radii by two pixels on each side. We preserve existing warnings smaller than the outer disk or disjoint from the proposed mask. The direct comparison uses color distance alone and always outlines the full rim.

## Results on 341 screw bags per seed

Each pair shows seeds 42 and 7. Means give each of the 82 damaged photos equal weight.

| Review | Pooled structural Dice | Mean structural Dice | Complete misses |
|---|---:|---:|---:|
| Off | 71.594 / 70.914% | 62.297 / 61.444% | 11 / 11 |
| Direct | 72.704 / 71.992% | 63.641 / 62.789% | 10 / 10 |
| Learned | 72.837 / 72.109% | 63.908 / 63.012% | 10 / 10 |

Only two masks changed in each run. On 016 the learned review covered 379 and 339 of 531 annotated pixels with 529 and 468 predicted pixels. On 072 both runs reduced the warning from 5,045 to 1,276 pixels and increased correct coverage from 538 to 887 of 984 pixels. All healthy and logical predictions stayed identical.

The direct and learned masks differed only on 016. Most of the gain comes from measuring rim color. The additional neural gain comes from limiting the extent of a partial change. We inspected benchmark failures and tried margins from zero to three pixels. With zero margin pooled Dice reached 72.790 / 72.065%. The margin, scoring rules and choice of representation remain engineered. These two examples provide limited evidence for generalization.

## Reproduction

Run the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags omitting `--end-profile`, with `--rim-color learned`, with `--rim-color direct` and with that option omitted. Refitting the learned module on the existing upstream models reproduced all 341 prototype masks per seed. The other four products use different routes and retain their earlier counts.
