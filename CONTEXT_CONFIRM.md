# Do two healthy references reject different false alarms?

The [neighborhood predictor](CONTEXT_ANNULUS.md) found housing damage on connector 019. It also warned on healthy pushpin 128. For the latter, the sum of distances to the closest healthy example at each location was 0.935 times its validation limit. The connector scored 1.365 times its limit. Conversely, [distance alone](CONTEXT_PEER.md) flagged normal printing on a wire. We therefore tried requiring both forms of evidence on the same connected region.

## Procedure

The [optional review](context_confirm.py) leaves every nonempty prediction intact. Four classifiers trained with artificial perturbations propose regions on previously clear photos. We keep a connected union that contains a pixel accepted by all four, provided both checks pass.

1. Total distance to healthy examples at matching positions exceeds the largest validation reference from individual model proposals.
2. Each of two networks predicting local features from eight neighbors three grid cells away has a peak standardized error above the largest validation peak at those positions. The peaks may occur at different points in the region.

Both limits come from healthy images. The choice of checks used benchmark feedback. The networks learn appearance without product coordinates. The proposal and confirmation rules remain hand-designed.

The [runner](context_confirm_check.py) refits the networks for each product and scans all 590 empty direct predictions. The [report](context_confirm_report.py) checks the first run against the earlier archives and applies the rule after [edge trimming and local recovery](CONTEXT_RESCUE.md), leaving 589 eligible photos. The starting masks stay fixed. Run B reuses the first four proposal seeds in another order and changes the prediction seeds. Run C changes all seeds.

## Five-product results

| Proposal seeds | Prediction seeds | Evidence | Physical overlaps / 432 | Healthy alarms / 575 | Structural Dice | Mean structural Dice | Targets / 15 |
|---|---|---|---:|---:|---:|---:|---:|
| Prior | — | — | 418 | 0 | 88.7327% | 75.7655% | 15 |
| 42, 7, 13, 29 | 42, 7 | Distance | 419 | 26 | 87.4947% | 75.8860% | 14 |
| Same | 42, 7 | Prediction | 419 | 1 | 88.7118% | 75.8860% | 14 |
| Same | 42, 7 | Both | 419 | 0 | 88.7303% | 75.8860% | 15 |
| 13, 29, 42, 7 | 13, 29 | Both | 418 | 0 | 88.7327% | 75.7655% | 15 |
| 31, 17, 5, 11 | 31, 17 | Both | 418 | 1 | 88.6991% | 75.7655% | 14 |

Run A reproduced the earlier candidate measurements. Only connector 019 changed. Its outline hit 816 of 1,166 damaged pixels with 1,968 predicted, scoring 52.07% Dice. That increased mean Dice per damaged photo by 0.121 points. The extra 1,152 incorrectly highlighted pixels explain the small pooled decline. Combined Dice went from 93.5166% to 93.5162%. All logical predictions stayed fixed.

Run B proposed exactly the same outline on 019. Its two predicted error ratios fell from 1.062 and 1.095 to 0.814 and 0.787. Both fell below one. Run C lost the proposal upstream and accepted healthy pushpin 080. Changing the final cutoff cannot recover a missing proposal. This limits the evidence for adopting this check. The next comparison should measure how stable a candidate is across fits before the four-way intersection, then evaluate the confirmation networks on fixed candidates.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_confirm_check "${roots[i]}" | cmp - "context_confirm_$i.txt" || exit 1
done
python -B -m context_confirm_report
python -B -m unittest tests.test_context_confirm tests.test_context_annulus tests.test_context_peer tests.test_context_rescue
```
