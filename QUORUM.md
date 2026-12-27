# How sensitive are the surface alarms to the training seed?

The [nearest-normal check](EXEMPLAR.md) found different damaged connectors in its two runs. Before examining the new seeds, define the following comparisons on the same saved upstream predictions.

* Use seed 42 with 13 on upstream run A and seed 7 with 31 on upstream run B. Within each pair, score the two scans from each start and take the strongest eligible normalized neural distance. Keep the existing 50% grid overlap requirement. A region can be selected by one start. The two starts do not have to agree.
* Compare the original 1.4 margin with a margin estimated solely from normal validation images. In each product, seed and scan, hold out one good photograph at a time. Normalize the held-out proposals using the maximum neural mean and maximum neural peak of the other photos. Use the largest eligible ratio over every holdout, all products and the starts in the comparison, with a floor of one. At prediction use the full normal validation reference and a strict greater-than test.
* Report single-start controls on the same upstream predictions. Count complete structural misses, alarms on good photos, mean and pooled structural Dice and all original pooled targets. Keep the old detector if the new approach adds false alarms or loses detections in either run.

This is a new-seed comparison on an already reviewed benchmark. It cannot establish transfer to unseen data. Only the proposed margin is estimated from good images. The agreement rule and earlier stages retain benchmark-informed choices.
