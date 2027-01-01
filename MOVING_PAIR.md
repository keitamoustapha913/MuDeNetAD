# Can healthy pairs teach a network to distinguish parts?

A bag can contain the right number of parts and still have two of the same kind. The [previous experiment](MOVING_MODES.md) used measured length groups to label crops. Here the network sees two grayscale crops together and learns to give them different roles. Neither role has a name or length label.

The existing motif search removes recurring compact parts. If the area distribution indicates two remaining parts, the two largest candidates supply aligned crops at a shared scale. The network scores each crop independently. Training maximizes the probability of either assignment with one part in each role. Swapping the two names leaves the loss unchanged. A control randomly pairs the same training crops before learning, then evaluates the original pairs.

We reject fits separating at most half the original training pairs. After learning, median dimensions in each predicted group provide the geometry for the earlier end masks. When the two roles agree, the weaker absolute logit measures conflict. Calibration requires a score strictly above the largest conflict on 60 healthy validation photos. Only empty [previous masks](MOVING_ERASURE.md) can receive a new warning.

## Screw bags
The same training scan ran on all five collections. Only screw bags qualified. Of 360 training bags, 359 yielded two candidates. Juice bottles, breakfast boxes, pushpins and splicing connectors received no pair model. This checks routing only on the other four products.

Both fits discovered a group near 115 pixels and one near 166 pixels. The role names reversed between runs. They separated 356 and 354 original training pairs. The shuffled controls separated 197 and 164, so the second control abstained. The first control also produced distinct median lengths, but flagged 28 healthy validation bags before calibration.

The table reports seeds 42 and 7 on the same 341 test photos. Overlap counts logical cases with at least one correct pixel. Dice scores are percentages.

| Method | Overlap of 137 | Alarms of 122 healthy | Mean logical | Pooled logical | Pooled combined |
|---|---:|---:|---:|---:|---:|
| Previous or calibrated shuffled | 52 / 52 | 0 / 0 | 35.31 / 35.31 | 83.90 / 83.90 | 82.94 / 82.94 |
| Original pairs before calibration | 105 / 108 | 5 / 6 | 57.43 / 58.37 | 84.17 / 84.18 | 83.02 / 83.03 |
| Original pairs after calibration | 89 / 90 | 0 / 0 | 53.23 / 53.65 | 84.30 / 84.30 | 83.34 / 83.35 |
| Earlier length supervision with expected total | 93 / 94 | 0 / 0 | 55.49 / 55.66 | 84.34 / 84.34 | 83.38 / 83.39 |

Learning from co-occurrence recovered 37 and 38 additional logical cases, four fewer per run than the earlier conservative review. Calibrated structural Dice remained 5.13% and 5.55%. Physical localization is still poor in this standalone experiment. The [full benchmark](SURFACE_JOINT.md) remains unchanged.

The training objective assumes complementary roles. Candidate selection, alignment, two-role routing and projecting discrepancies onto ends still use engineered rules. Crops preserve visual size cues. The result supports learning a distinction from paired photos without explicit length labels. It cannot establish that the network has learned semantic identities or generalizes to other inventories. Test failures informed development.

## Reproduction

Use the vision environment. The archive is compressed JSON encoded in base64. It contains fit statistics and sparse conflicts with annotated, overlapping and predicted pixel counts. The report verifies coverage against the earlier test records.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m moving_pair_check "${roots[@]}"
python -B -m moving_pair_check .artifacts/cross/screw_bag | cmp - moving_pair_results.txt
python -B -m moving_pair_report
python -B -m unittest tests.test_moving_pair
```
