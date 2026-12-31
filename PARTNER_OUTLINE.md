# Finding a missing partner at the free end

The baseline highlighted just 3,956 of 7,602 marked pixels in connector photo 037 at seed 42. A long wire can bend, so a good estimate of the position of one end can still give a poor estimate of the other. We tested the [earlier loose-end idea](SITE_LOOSE_ENDS.md) against the current five-product replay.

We find a recurring pair and its axis in healthy training images. For each end, a bright region estimates the full body and a smaller colorful region estimates an internal edge. We describe each body by width, height, distance from its center to that edge and vertical offset relative to the connection. A small neural network predicts the opposite description from each visible description. Both directions share weights. When exactly one bright body and one colorful core remain, we trace the connecting strip from that core and place the predicted body at the free end. The control copies the visible description with the same placement rule.

The assumption that the loose tip corresponds to the edge of the colored region is engineered. An initial direction error placed the center on the wrong side of this edge. A mirror test now checks the convention. We used benchmark failures during development.

## What did the network learn?

351 of 360 healthy training photos and 58 of 60 validation photos supplied measurable pairs. No validation photo triggered a replacement. On the 58 measurable examples at seed 42, predicting the partner reduced mean absolute height error from 2.41 to 2.25 pixels and horizontal offset error from 4.53 to 2.45 pixels. Shuffling input photos raised height error to 41.48 pixels. These measurements test the relationship on intact pairs. They cannot establish where an exposed tip should be placed.

## Retrospective localization

The same fit procedure declined the other four collections in both runs. Across all 312 connector test photos it proposed replacements only on the same 12 logical photographs (035–046). Each pair below gives seed 42 then seed 7.

| Method | Mean Dice on 12 | Lowest Dice on 12 | Pooled logical Dice across connectors |
|---|---:|---:|---:|
| Current replay | 82.45 / 81.28 | 49.11 / 47.18 | 95.57 / 95.66 |
| Copy at tip | 90.79 / 90.79 | 78.78 / 78.78 | 95.81 / 95.92 |
| Neural prediction at tip | 90.37 / 90.41 | 79.91 / 79.91 | 95.78 / 95.89 |

Copying improved nine photos and neural prediction improved eight in each run. Both lost accuracy on some photos. The shared placement accounts for most of the gain. The neural fit helped on intact pairs but has no demonstrated average advantage over copying on missing bodies. Both proposals remain experimental. The pooled columns substitute the measured proposals into the [saved baseline](FIVE_PRODUCT_PROGRESS.md). A fresh full evaluation with the replacement enabled is still needed.

Run `python -B -m partner_outline_check` with the five collection directories as arguments. The [measured proposals](partner_transfer_results.txt) and [affected baseline counts](partner_baseline_counts.txt) give annotated pixels, overlapping pixels and predicted pixels in that order. For each photo, divide twice the overlap by the sum of annotated and predicted pixels. Average these fractions equally for the 12-photo mean.
