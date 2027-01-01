# Can the network tell a damaged part from a missing one?

The [hidden region model](MASKED_THRESHOLD.md) struggled with loose items. We searched all five collections for recurring patches with a consistent count. Only screw bags qualified. The search found four compact parts per bag. This check covers a subset of the inventory.

We used the four strongest matches in each healthy image as examples of parts and the next eight as background examples. These automatic labels can be wrong. A small network estimates how much of a crop looks like a part. For half the examples in the experimental training batches, we blended part and background crops from one photograph and taught the network to predict the visible fraction. The control saw intact crops only. We averaged predictions over four rotations.

We flagged a shortage when the fourth strongest match was weaker than in every healthy validation image. For confirmation, the network had to agree using its own validation limit. Every warning highlighted the same broad area learned from training positions.

| Check | Logical photos flagged | Damaged photos flagged | Combined pooled Dice |
|---|---:|---:|---:|
| Original matches | 12 | 7 | 25.90% |
| Intact training, seed 42 | 12 | 4 | 26.83% |
| Intact training, seed 7 | 12 | 5 | 26.51% |
| Partial visibility, both seeds | 12 | 2 | 27.51% |

Both partial fits removed 568,390 highlighted pixels on damaged bags while retaining the same 12 logical warnings. None of these shortage checks flagged a healthy photo. Removing broad warnings also removed some true overlap. Structural Dice fell from 1.07% to 0.75%. This experiment isolates shortage reasoning. It cannot replace the physical detector or the [earlier search for displaced centers](MOTIF_PRESENCE.md).

## Can it spot a wrong combination?

A second network added up learned appearance weights for the four crops, ignoring their order. It practiced distinguishing intact groups from groups with one random substitution from another bag. Some substitutions are compatible. As a control we shuffled the training crops between bags before learning.

On 32 substitutions per healthy validation photo, the network scored the changed group higher 61.64% and 63.52% of the time, counting ties as half. The shuffled controls scored 44.01% and 48.12%. With the highest healthy validation score as cutoff, seed 42 flagged no test photos. Seed 7 flagged three logical photos and one healthy photo. The synthetic exercise did not yield reliable real warnings. Neither experiment changes the [five-product inspector](FIVE_PRODUCT_PROGRESS.md).

## Reproduce

Use the directories in [the setup guide](LIVE_INVENTORY.md). The footprint audit reads annotations separately from training and scoring. The exchange file lists the probe score, cutoff and photo identifiers for each seed with control off and on.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m moving_evidence_check "${roots[@]}" | cmp - moving_evidence_results.txt
python -B -m moving_footprint "${roots[2]}" | cmp - moving_footprint_results.txt
python -B -m moving_evidence_audit moving_evidence_results.txt moving_footprint_results.txt
python -B -m moving_exchange_check "${roots[2]}" "${roots[0]}" "${roots[1]}" "${roots[3]}" "${roots[4]}" | cmp - moving_exchange_results.txt
python -B -m unittest tests.test_moving_evidence
```
