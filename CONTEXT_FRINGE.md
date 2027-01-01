# Can the detector learn where to stop expanding a warning?

The [spatial vote](CONTEXT_QUORUM.md) had opposite outcomes on two bags. On 009 expanding the outline recovered most of a large tear. On 001 nearly all added pixels were wrong. We therefore tried to predict which individual extensions are justified by the image and the surrounding votes.

## How it works

The four networks vote on missing material. Pixels with at least three votes form the core. Connected pixels with one or two votes can be added. A [small neural network](context_fringe.py) decides separately for each disputed pixel using the fraction of votes, distance from the core, brightness and local averages of votes and foreground at four scales. It has two hidden layers of 32 and 16 units. The shapes of the neighbourhoods and the three-vote rule are still engineered.

Training uses fresh artificial cuts on healthy images from practice groups 1 and 3. Two out of three cuts are near edges. The target is whether that pixel was removed. The classifier receives no real damage annotations. Every fifth image is reserved for a synthetic check. These photos already contributed to the earlier choice of voting method, so the separation concerns only this new classifier. Training and synthetic evaluation include only exercises with a three-vote core.

The two [previous practice assignments](CONTEXT_SPLIT.md) exchange which group selects the method for each pair of networks. We repeat classifier training with seeds 42 and 7 for each assignment. Both upstream inventory fits receive the same candidate outlines wherever their own earlier predictions are empty. No decision can create a core or erase one. The check therefore addresses outline quality only. Complete misses can still occur even when a warning exists.

## Reproduction

Run in the vision environment with the split and vote archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_fringe_check .artifacts/cross/screw_bag | cmp - context_fringe.txt
python -B -m context_fringe_report
python -B -m unittest tests.test_context_fringe tests.test_context_quorum tests.test_context_split
```

The [runner](context_fringe_check.py) checks calibration and reproduces all test and healthy audit core and grown counts before recording either learned result. The [report](context_fringe_report.py) checks that the counts for correct and extra pixels lie between the core and growth bounds. Count checks alone cannot prove identical masks.

For new images, fit a QuorumReview on sorted healthy training and validation photos. If it qualifies, call context_fringe.learn(review, images) on the same sorted training images and then context_fringe.predict(review, model, image, prior). An unavailable classifier leaves the prior unchanged.

## What failed

Each assignment yielded 93 usable training examples with 24,630 or 22,586 disputed pixels, and 23 synthetic calibration examples. The runner reproduced the entire results file byte for byte on a second fit.

| Assignment | Mean synthetic core Dice | Full growth | Classifier seeds 42 / 7 |
|---|---:|---:|---:|
| 13 | 90.35% | 89.20% | 92.26 / 92.30% |
| 31 | 91.01% | 89.55% | 92.67 / 92.65% |

On real bags, always using the classifier reduced pooled structural Dice by 1.11 to 1.58 percentage points relative to full growth. It improved bag 001 by 12.03 to 14.77 points but lost 38.50 to 44.16 points on 009. In assignment 13 the classifier retained only 957 or 973 of 3,091 correct pixels on 009. That proposal contained 2,586 disputed pixels. The largest disagreement in the calibration exercises was 1,002 pixels.

## Limit edits to the observed range

We added a fallback after inspecting these failures. Measure the maximum number of disputed pixels on the calibration exercises. When a new proposal exceeds that maximum, preserve full connected growth. Otherwise use the network. The limit comes from healthy exercises. This rule assumes consistent image scale. In live use pass the result of context_fringe.calibrate(review, images) as the limit argument to predict.

The report replays this decision by choosing the corresponding stored counts for each whole proposal. Assignment 13 kept full growth on 009. Assignment 31 had a limit of 778 pixels and kept full growth on 001, 009 and 015. Removing the largest calibration example lowered the limits to 806 and 684 without changing any decisions.

| Assignment | Upstream seed | Full growth structural Dice | Bounded classifier seeds 42 / 7 | Mean per damaged photo, seeds 42 / 7 |
|---|---:|---:|---:|---:|
| 13 | 42 | 52.080% | 52.344 / 52.344% | 30.472 / 30.463% |
| 13 | 7 | 53.254% | 53.407 / 53.402% | 30.874 / 30.864% |
| 31 | 42 | 53.487% | 53.631 / 53.631% | 31.319 / 31.310% |
| 31 | 7 | 54.655% | 54.678 / 54.681% | 31.725 / 31.717% |

All eight paired comparisons improved by 0.023 to 0.264 points in pooled structural Dice and 0.065 to 0.284 points in mean structural Dice. They share photos and fitted networks. These small gains are retrospective and do not establish generalization. Logical Dice stayed at 84.33% or 84.35%, combined Dice ranged from 83.76% to 83.82%, and no healthy test bags were flagged. The same one of 120 healthy controls was still flagged.

Only 37 to 39 of 82 damaged bags had any correct overlap. The larger remaining problem is missing proposals. Further boundary refinement by itself cannot reach the structural target. This separate experiment leaves the full five-product system unchanged.
