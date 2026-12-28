# Can both ends of a part look like a free tip?

After [checking openings and stains](SITE_COMPACT_CORE.md), the detector still marked most of bags 024 and 037. Both contained an elongated part with a missing attachment. The detector had rejected the compact part combination in 037, even though its compact count was correct. We tested the same independent review of elongated parts on every large inventory warning.

## Training from healthy pairs

The existing span detector estimates typical lengths and a scale from healthy images. For high-confidence normal spans, sample two patches looking inward. One starts where the attachment meets the shaft, the other at the free tip. A shared convolutional network learns to give high scores to free tips and low scores to attached ends. Random shifts simulate imprecise measurements.

We also collect shortened contour proposals from healthy photos. Their two ends have no individual labels. The training loss penalizes a positive average score on these pairs. This teaches the network that a single convincing tip is insufficient evidence of damage. The training data supplied 352 reference spans and 1,250 shortened proposals.

At inference, two nearby proposals must agree within half a learned scale at both ends. Their weaker average score must exceed zero and the highest such agreement on healthy validation images. As in the preceding experiment, only incoming warnings larger than one crop per expected compact part are eligible.

We do not know which end originally held the attachment. Both positions receive a rectangle with width estimated from healthy templates. This deliberately includes an extra location. The shortened length allowance of 1.6 scales, proposal aspect limits, alignment, patch sizes, agreement rule and outline construction are engineered. Test failures influenced the design.

## Paired replay

We trained the review on each run's fitted span model and healthy photos. We applied it to all 341 incoming masks in memory. Healthy alarms count in the pooled denominator.

| Seed | Review | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---|---:|---:|---:|
| 42 | Opening and color | 4.981% | 19.084% | 83.902% |
| 42 | Also check endpoints | 6.889% | 20.344% | 85.423% |
| 7 | Opening and color | 5.543% | 18.758% | 85.742% |
| 7 | Also check endpoints | 8.355% | 20.026% | 87.415% |

Only two masks changed per run. Both previously had some overlap, so complete structural misses stayed at 47 and 46 out of 82. Logical Dice stayed at 88.882% and 90.220%. Healthy alarms stayed at 10 and 5 out of 122.

| Seed | Photo | Previous area | Revised area | Annotated area | Revised intersection |
|---|---|---:|---:|---:|---:|
| 42 | 024 | 131,382 | 1,836 | 1,448 | 874 |
| 42 | 037 | 127,702 | 1,868 | 1,376 | 868 |
| 7 | 024 | 150,456 | 1,861 | 1,448 | 879 |
| 7 | 037 | 150,815 | 1,823 | 1,376 | 868 |

With a single proposal and a zero threshold, three logical photos per seed would also have changed. Calibrating that single proposal on healthy validation data protected those photos but missed 024 at seed 7. Requiring agreement recovered both examples in both runs. Applying the agreement rule without restricting it to broad warnings would have flagged two healthy photos at seed 42 and one at seed 7. These are exploratory controls on the same benchmark.

The results still depend heavily on a handful of oversized warnings. The endpoint experiment has evidence on only two damaged photos. Bags 017 and 038 still receive broad warnings in both runs and 033 does in the first.

## Reproduction

```bash
python -m unittest tests.test_site_bare_ends tests.test_site_compact_core
python -m normal_parts.site_inventory_check "$BAGS" --partial --local --unseen --interior
python -m normal_parts.site_inventory_check "$BAGS" --partial --local --unseen --interior --bare-ends
```

## Fresh verification

The second reproduction command refitted the inventory and reviews from disk for both starts. All reported Dice scores, complete misses and healthy alarm counts matched the paired replay at the displayed precision. The [angular gap experiment](SITE_ARC_GAP.md) starts from these predictions.
