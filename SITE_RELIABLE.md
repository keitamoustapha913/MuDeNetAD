# Which parts can predict a product variant?

The [earlier classifier](SITE_VARIANT.md) gave every patch the appearance group of its entire photo. Background and moving parts may have little information about that group. We now train a separate small network for each of 121 overlapping windows. Each sees only a local description of color, texture, extreme values and a coarse four by four picture of its window. All products use the same procedure.

## Choosing trustworthy windows

The previous appearance clustering uses all good training photos. It gives each photo a provisional label. A random quarter of those photos is withheld from fitting the local classifiers. We measure the share of correct predictions in each provisional group on that quarter and average the shares, giving each group equal weight. This tests agreement with the clustering. It cannot establish that the clusters have the intended meaning.

We try minimum balanced accuracies of 80%, 90% and 95%. Each eligible window votes for its preferred group with the probability gap between its first and second choices. We average each group's two strongest votes, counting missing votes as zero. The second highest group score measures disagreement. A warning must beat every good validation photo from that collection. Windows overlap, so the two strongest votes can come from the same object.

The original training separation cutoff of 0.2 activates this check on boxes, bottles and connectors. Pushpin and screw-bag predictions remain unchanged. We compare three outlines. The first interpolates local confidence multiplied by held-out accuracy. The second also weights pixels by the square root of the share of color variation explained by the group. The third uses only that share of variation.

## Results

At 95% minimum balanced accuracy, the two runs retained 31 / 31 windows on boxes, 63 / 69 on bottles and 22 / 16 on connectors. Even at that cutoff, none of the last 22 logical bottle cases triggered a variant warning. The second strongest group score reached 0.9994 / 0.9996 on normal validation bottles, leaving almost no room for an abnormal score to exceed it.

| Method | Logical Dice (%) | Mean logical Dice (%) | Logical misses | Good photos flagged |
|---|---:|---:|---:|---:|
| Previous shared detector | 72.84 / 72.82 | 53.32 / 53.21 | 128 / 128 | 19 / 22 |
| 80% reliable | 72.10 / 72.13 | 53.37 / 53.29 | 124 / 123 | 23 / 25 |
| 90% reliable | 72.19 / 71.96 | 53.37 / 53.45 | 124 / 119 | 22 / 28 |
| 95% reliable | 72.19 / 71.95 | 53.43 / 53.34 | 124 / 123 | 24 / 31 |

Pairs show starts 42 and 7. These comparisons use the second outline at half peak on blank photos only. Reliability alone failed to establish independent evidence. Nearby windows can all see the same surrounding material. The next comparison masks the dominant signal before fitting a second predictor.

Run `python -m normal_parts.site_reliable_check` with all five product directories, then `python -m normal_parts.site_variant_results site_reliable`. The output indices 0, 1 and 2 correspond to 80%, 90% and 95% balanced accuracy. These are development results. No main detector changes were made.
