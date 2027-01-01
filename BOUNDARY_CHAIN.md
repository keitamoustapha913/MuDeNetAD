# Do learned edge expansions survive the earlier reviews?

The [strip experiment](BOUNDARY_STRIP.md) used the original archived predictions. We now refit the later corrections and apply the same strip networks to their outputs. This matters because a network could restore pixels that a previous stage correctly removed.

## What was rerun

The [runner](boundary_chain_check.py) starts with 1,568 saved seed 42 predictions. It refits [inventory, appearance and surface checks](SURFACE_JOINT.md), the [two-model edge trim](CONTEXT_WEAVE_EDGE.md) and [empty-mask recovery](CONTEXT_RESCUE.md). It checks annotation size, correctly predicted pixels and total predicted area against the earlier results for each input and each reviewed mask. These count checks do not prove bitwise equality. The upstream inspector stays fixed.

Four strip classifiers trained on normal bottle, breakfast box and screw bag photos each vote to add exterior pixels with scores above 0.95. We store a histogram of the 15 nonempty vote combinations and a matching histogram for correct pixels. This supports exact recounts for individual networks and all vote thresholds. Empty predictions stay empty. The votes can only expand masks.

## Learning when to accept an edit

We compare unrestricted growth, a rule rejecting expansions above 10% of the current area, and a [learned decision](boundary_support_vote.py). The decision network uses the fraction of proposed pixels receiving each number of votes, total proposed area relative to the starting area, the required votes and the fraction satisfying that requirement. It predicts whether an expansion improves Dice. We train with binary cross-entropy weighted by the magnitude of the change in simulated Dice.

For this additional network, 96 healthy validation photographs from the first three products supply training examples. The remaining 80 supply a disjoint simulation check. A fixed photo split is independent of crop and mark generation. Each photo supplies 24 crops, one third with an intact narrow stroke and the rest with the existing painted mark simulator and its controls. We omit crops without proposed pixels and train decisions at each nonempty vote threshold. The two decision seeds use different crops, marks and network initialization with the same four strip predictors. No real defective masks enter either training stage. The upstream detector uses healthy examples of all five products.

## Checking the decision on disjoint healthy source photos

With four votes required, the [simulation audit](boundary_support_split.txt) measures the change in mean Dice over crops with at least one proposed pixel at any vote count. Rejected proposals contribute zero gain. The two sets contain 1,018 and 989 such crops. Values show seeds 42 / 7.

| Decision | Improved crops | Worsened crops | Mean Dice change in points |
|---|---:|---:|---:|
| Unrestricted | 429 / 419 | 274 / 263 | +4.342 / +4.160 |
| Growth up to 10% | 160 / 144 | 222 / 208 | +0.190 / +0.107 |
| Learned score above 0.5 | 327 / 344 | 72 / 87 | +4.389 / +4.426 |
| Learned score above 0.9 | 187 / 210 | 29 / 33 | +3.659 / +3.484 |

These scores measure the simulator. The artificial underfilled masks can require substantial growth, and their size distribution need not match real predictions.

## Real outlines and the simulation mismatch

With four votes required, 289 of 350 simulated training expansions above 10% improved the mask at seed 42. The corresponding number at seed 7 was 310 of 374. On real physical defects only 3 of 17 such expansions improved the mask. Their mean change was −6.617 Dice points. The 191 smaller expansions averaged +0.122 points. The learned rule had good reasons to accept large expansions in the simulator, and the same behavior was costly on real defects.

We also [paired each artificial mark](boundary_support_shift.py) with its exact outline and a version eroded by one pixel, skipping empty erosions. Even a single pixel can be a large fraction of a small mark. Among unanimous expansions above 10%, 551 of 589 and 557 of 595 improved the simulated masks. This failed to correct the mismatch. On real images the paired model without an area limit gave mean structural Dice of 75.561% and 75.557% with four votes required, below the starting 75.765%.

| Review | Pooled structural Dice | Mean structural Dice | Pooled targets |
|---|---:|---:|---:|
| Starting review | 88.733% | 75.765% | 15 |
| Four votes, unrestricted | 88.795% | 75.559% | 15 |
| Four votes, learned decision above 0.5, seed 42 | 88.758% | 75.609% | 15 |
| Four votes, learned decision above 0.5, seed 7 | 88.762% | 75.640% | 15 |
| Four votes, 10% limit | 88.803% | 75.819% | 15 |
| Three votes, 10% limit | 88.830% | 75.849% | 15 |
| Two votes, 10% limit | 88.857% | 75.896% | 15 |
| One or more votes, unrestricted | 88.876% | 75.436% | 14 |
| One or more votes, 10% limit | 88.897% | 75.915% | 15 |

All four individual strip fits with the limit improved pooled and mean structural Dice. They ranged from 88.827% to 88.864% pooled and 75.842% to 75.923% mean. These comparisons hold the upstream results fixed. The seed 13 model alone had a slightly higher mean than the union.

## Optional combined review

The [ExpandedReview](boundary_chain.py) applies the union with the 10% limit after the earlier stages. Supply the five roots in benchmark order and the root for the product being inspected. The product name does not enter the growth decision.

```python
from boundary_chain import ExpandedReview

review = ExpandedReview(roots, root)
mask = review.predict(image, inspector.predict(image))
```

| Product | Logical Dice | Structural Dice | Combined Dice | Mean physical Dice |
|---|---:|---:|---:|---:|
| Juice bottles | 88.70% | 87.51% | 88.54% | 79.01% |
| Breakfast boxes | 92.86% | 89.62% | 92.06% | 69.77% |
| Screw bags | 96.14% | 85.31% | 95.92% | 76.11% |
| Pushpins | 94.44% | 85.10% | 94.29% | 80.53% |
| Splicing connectors | 95.83% | 89.88% | 95.51% | 74.41% |
| All | 94.08% | 88.90% | 93.55% | 75.91% |

Of 432 physical cases, 186 improved and 104 worsened. Of the 28 weak partial outlines, 14 improved and five worsened, averaging +0.630 points across the 28. Pushpin pooled physical Dice declined from 85.18% to 85.10%, and connector logical Dice declined from 95.86% to 95.83%. Overlap remained 561 of 561 logical cases and 418 of 432 damaged cases. All 575 healthy photos stayed clear. The option remains separate from the default inspector. The limit and vote policy were selected using the same benchmark. The results are retrospective.

## Reproduction

Run in the vision environment. The first loop refits the review chain. The second simulates training data for the alternative learned decision. The [report](boundary_chain_report.py) prints pooled logical, pooled structural, mean structural, pooled combined, pooled and mean pushpin structural Dice, target count, improved and worsened physical outlines, and mean change on the original 28 weak partial outlines.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m boundary_chain_check "$i" "${roots[@]}" | cmp - "boundary_chain_$i.txt" || exit 1
done
for seed in 42 7
do
    python -B -m boundary_support_vote "$seed" "${roots[@]}" | cmp - "boundary_support_vote_$seed.txt" || exit 1
done
python -B -m boundary_support_check "${roots[@]}" | cmp - boundary_support_split.txt
python -B -m boundary_chain_report
python -B -m boundary_support_shift "${roots[@]}" | cmp - boundary_support_shift.txt
python -B -m boundary_shift_report
python -B -m unittest tests.test_boundary_chain tests.test_boundary_strip
```
