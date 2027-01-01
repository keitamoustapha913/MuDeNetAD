# Which stage loses small defects?

The [confirmation experiment](CONTEXT_CONFIRM.md) lost connector 019 when we changed seeds. Two explanations suggested different corrections. If three classifiers still found the damage, unanimity might be too strict. If none found it, changing the vote would have little effect.

We refit four classifiers and four neighborhood predictors on healthy images per collection, with seeds 42, 7, 13, 29 and independently 31, 17, 5, 11. We inspected all 590 empty direct predictions. For each of the 15 damaged photos we counted correct pixels in each classifier mask before voting, and the most votes at any damaged pixel. Ground truth enters these measurements only after prediction.

The [review](context_consensus.py) groups touching warnings from any of the four classifiers. We vary the minimum number that must agree at one pixel in a group. We keep the original total distance check. On surviving regions we compare separately calibrated pairs of neighborhood predictors with an average of four standardized error maps. We calibrate the peak, mean or root mean square of that average against its largest value across healthy validation images at the same locations.

## Where does the signal disappear?

Only connector 019 had any correct pixel in any of the eight individual proposal masks. On 019, the four masks in group A covered 618, 785, 657 and 437 damaged pixels. Group B covered 799, 778, zero and 674. Dropping unanimity in favor of three votes restored the second proposal. No vote on these masks can recover the other 14 photos. A separate local review already recovers one of those, connector 044.

The table starts after that local review and edge trimming. Entries give group A / B. All methods require the healthy distance check.

| Votes | Additional test | Damaged photos touched / 432 | Healthy alerts / 575 |
|---|---|---:|---:|
| 4 | None | 419 / 418 | 26 / 28 |
| 3 | None | 419 / 419 | 27 / 33 |
| 3 | Peak of averaged map | 418 / 419 | 0 / 2 |
| 3 | Mean of averaged map | 419 / 419 | 10 / 12 |
| 3 | Root mean square | 419 / 419 | 3 / 5 |

We then required three proposal votes and at least two of four individual prediction peaks above their healthy references. We accepted the first group's outlines only when the other group also flagged the photo. The second group need not agree on the location. With either order this yielded 419 physical overlaps, zero healthy alarms and 15 pooled passes. The two orders share the same networks. They are a sensitivity check on which outline to retain.

## Fresh seeds failed to reproduce the gain

We applied the paired rule again with seeds 101, 103, 107, 109 and 113, 127, 131, 137. The first group had three overlapping votes on connector 019 but no region cleared the distance limit. The second group had four overlapping votes and exceeded the distance limit by a factor of 1.804. Only one of its four neighborhood predictors cleared its own limit. Both groups warned on healthy pushpin 126.

| Review | Physical overlaps | Healthy alerts | Pooled structural Dice | Mean structural Dice | Targets passed |
|---|---:|---:|---:|---:|---:|
| Previous combined replay | 418 | 0 | 88.7327% | 75.7655% | 15 |
| Original groups, first outline | 419 | 0 | 88.7303% | 75.8860% | 15 |
| Fresh groups, first outline | 418 | 1 | 88.6973% | 75.7655% | 14 |

We left the rule out of the accepted detector. These are fresh fits on the same development photos, with fixed upstream predictions. They test sensitivity to initialization. They cannot establish generalization to new products.

## Choosing the next limitation

On the earlier combined replay there are 14 empty physical misses, plus 28 partially located cases below 50% Dice. Of those partial cases, 11 are breakfast boxes and nine are connectors. The two most severe examples show opposite errors. Breakfast box 023 covers 1,014 of 1,032 annotated pixels but marks 9,663 pixels. Connector 051 covers only 75 of 1,390 annotated pixels and marks 96. A learned outline correction needs to handle both expansion and contraction. Further changes to the vote alone have little reach.

## Reproduction

Run in the vision environment. The [report](context_consensus_report.py) verifies the four-vote regions and first two error ratios against both prior runs before comparing all methods on the same archived upstream predictions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_consensus_check "${roots[i]}" | cmp - "context_consensus_$i.txt" || exit 1
    python -B -m context_consensus_check "${roots[i]}" fresh | cmp - "context_consensus_fresh_$i.txt" || exit 1
done
python -B -m context_consensus_report
python -B -m unittest tests.test_context_consensus tests.test_context_confirm
```
