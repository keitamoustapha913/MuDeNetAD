# What if both members of a pair are too short?

Seven screw bags had two visibly short shafts. The [earlier partner estimator](SITE_SPAN_PARTNER.md) used the other length as context. With both lengths around 37 aligned samples it could predict 122, far beyond the normal long length of 85. The previous pipeline often highlighted only a fraction of the missing regions.

## Learning to complete both parts

The [new model](normal_parts/site_joint_completion.py) uses pairs of measured lengths from 60 healthy validation images. These photos are part of fitting. We discard pairs outside the existing tolerance of seven samples around the two learned lengths, retaining 52 and 51 pairs at seeds 42 and 7. We include both orders and randomly hide the end of each member independently. A small neural network predicts whether each position along the first axis would be occupied before hiding the ends. Reversing the inputs gives the other prediction.

If both are short, either could have been the longer member. We count positions with predicted occupancy at least 25% to include plausible alternatives. The [existing alignment](SITE_SHORTFALL.md) follows the visible portion. We require two positive detection scores, no strong third detection and both original and realigned lengths below the short normal range. At least one realigned shaft must extend beyond the head by more than the tolerance. The review replaces the earlier mask with both projected extensions. This can hide unrelated simultaneous defects.

## Does the partner matter?

We split the retained pairs by alternating index, trained on one half and hid the shorter member down to 38 samples in the other half. We compared with a fit after randomly shuffling the second column across training pairs in both orders. The metric is mean absolute error against the measured short endpoint in aligned samples.

| Training | Seed 42 | Seed 7 |
|---|---:|---:|
| Intact pairs | 1.35 | 1.08 |
| Shuffled pairs | 26.65 | 26.88 |

Before filtering unreliable measurements the intact-pair errors were 23.2 and 1.3 on the unfiltered split. Filtering changes both the training and evaluation subsets. The comparison with shuffled pairs uses identical evaluation subsets within each seed. The upstream detector and tolerance already used these healthy photos. This probes the completion model and does not establish independent generalization.

## Results on 137 logically defective bags

Pairs show seeds 42 and 7. The two fixed controls extend both axes to the same learned normal length.

| Method | Pooled logical Dice (%) | Mean logical Dice (%) |
|---|---:|---:|
| Incoming | 95.553 / 95.352 | 78.115 / 78.438 |
| Short length | 95.573 / 95.323 | 78.881 / 77.802 |
| Long length | 95.642 / 95.382 | 80.395 / 79.256 |
| Joint completion | 95.642 / 95.384 | 80.393 / 79.268 |

All seven affected photographs improved at both seeds. The long-length control effectively ties the network. The paired experiment above shows context sensitivity when one member is visible. On these seven real cases both members were short, so including both plausible extensions explains the gain. Only screw bags supplied the required paired model. The two-part assumption, decision thresholds and rectangular outlines remain engineered. The benchmark informed development.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --joint-completion
python -m unittest discover -s tests -p test_site_joint_completion.py
```

For the separate context probe, call `partner_audit(lengths, twin.templates.shape[-1], seed)` after filtering in `extend`. The replay reused the fitted span and upstream predictions, refit the aligned model and completion network, and rescored all 341 bags. We checked class order, truth areas and overlap bounds for all four methods across 1,568 photographs per seed. The other four products retained their predictions. No healthy or structural predictions changed.
