# What should be visible inside a connected housing?

The [joint detail experiment](SITE_JOINT_DETAIL.md) located some damage in every connector photo. The worst outline at both seeds covered about 7% by Dice. In photo 031 the detector followed a diagonal background edge beside a loose wire. It also missed the empty contact inside the transparent housing. Several other photos had the same second omission.

## Learning from healthy pairs

The existing bridge model finds paired supports, recurring spacing and attachment sites. After aligning both supports we divide them into repeated cells. On healthy photos the wire indicates which cell on each side should be occupied. We keep pairs where both assignments agree, giving 359 and 358 training pairs for seeds 42 and 7. Other cells supply empty examples. This builds on the earlier [contact experiment](normal_parts/site_contact.py) and uses the current inventory model's aligned crops.

We compare occupied and empty examples at each pixel, dividing the difference in means by the typical variation. The largest connected area above half the smoothed peak locates a useful window. The two fits selected 23 by 16 and 23 by 17 pixels. A small neural classifier learns occupancy from these windows. Neither the window coordinates nor the training labels are supplied by hand.

For a small existing warning we check whether one housing appears entirely empty while its partner contains a confident occupied cell. We use the partner's cell index to locate the missing contact. We estimate its outline from the learned window center, repeated spacing and wire width. When the original warning crosses more than one cell spacing we realign its length with the expected contact. This remains a specialized rule. The score cutoffs of −4 and +4, the small warning area limit of one squared spacing and the outline construction are engineered.

## Comparison

As a simple control, project the same resized patches onto the difference between the two training means, centered at their midpoint and divided by the squared distance between means. Take the maximum cell score per side and the weaker of the two sides. The lowest healthy validation scores were −0.735 and −0.790 on 60 and 59 usable pairs. None of the seven affected photos fell below those limits. The neural scores on these photos fell below −5 at both seeds, while the corresponding healthy minima were +0.73 and −0.63. This comparison concerns separation from healthy examples on this benchmark.

| Structural photo | Previous Dice, seeds 42 / 7 | With contact completion |
|---|---:|---:|
| 024 | 16.67 / 16.67% | 76.96 / 78.45% |
| 026 | 34.01 / 34.01% | 74.40 / 72.48% |
| 027 | 49.67 / 49.67% | 79.81 / 76.03% |
| 028 | 44.54 / 44.54% | 80.42 / 77.71% |
| 029 | 43.36 / 43.36% | 70.67 / 67.21% |
| 031 | 7.07 / 6.95% | 76.28 / 75.24% |
| 032 | 46.67 / 46.57% | 71.90 / 70.25% |

The [paired replay](site_socket_fill_counts.csv) changed only those seven masks in each run. Mean structural Dice on the 85 damaged connectors rose from 67.85 / 67.91% to 71.24 / 71.15%. Small cuts and incomplete surface outlines remain important errors. Use the [shared command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--contact`. This is a retrospective benchmark comparison.

Fresh end-to-end connector runs reproduced all 624 records, including predicted area, annotated area and overlap for each photo at both seeds.
