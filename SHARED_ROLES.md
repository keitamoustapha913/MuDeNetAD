# Learning how many groups explain a normal inventory

The [earlier network](SHARED_BALANCE.md) learned two kinds of items in breakfast boxes. Two missed screw bags contained the expected total of six parts, including four compact parts and two elongated parts. Counting those broad families left the mistake invisible.

## A shared learning exercise

Give a network the appearance of each item separately. Reward it for distinguishing items while keeping the sum of its predictions consistent across healthy sets. The loss is the variance of the sums minus half the variance of the individual outputs, summed across output channels.

A single network allowed as many outputs as items used only two on the healthy validation sets of both products. We therefore tried dividing a group again. Each child network normalizes its own inputs and repeats the same exercise. A split survives only when both sides are populated and the counts agree on every complete healthy training and validation set. A singleton or an inconsistent group stops splitting. Each split is binary. The number of final groups and their counts are inferred.

| Collection | Complete training sets | Complete validation sets | Counts learned in both runs |
|---|---:|---:|---|
| Breakfast boxes | 351 of 351 | 62 of 62 | 2, 1 |
| Screw bags | 236 of 360 | 34 of 60 | 2, 2, 1, 1 |

The same objective produced different partitions. Shuffling individual items between training sets left no accepted split for either collection at either seed. On a synthetic test with three distinct appearances and randomly ordered items, the model recovered counts of 1, 2 and 3 and located the surplus group after a substitution. It received no target counts.

## What still comes from engineering

The two input procedures differ. For recurring items in a region we reuse color and texture summaries from centered crops. For moving parts we measure brightness around detected centers at multiple radii, plus the estimated scale. Existing detectors propose compact interiors and elongated contours. We estimate the usual number of elongated contours separately from the number of recurring lengths. Two contours occurred on 98 of 120 sampled healthy photos.

The first bag split coincided with the two proposal families. The next splits separated two compact groups and two lengths. The model never receives item names. This is evidence for learning count relationships given proposed parts. The proposal mechanisms already provide strong visual cues.

Only 163 of 341 bag test photos supplied complete sets. The network abstains on incomplete sets. The other three collections did not qualify. The live inspector replaces the previous binary inventory step and retains the preceding [surface inspector](SHARED_INJURY.md). It only fills empty predictions. For fixed regions it highlights the nearest territories of excess items. For freely moving sets it highlights the learned accessible area, since a missing part has no fixed position.

## Results and controls

Pairs show seeds 42 and 7. The first split alone reproduced the previous per-photo counts. Further splitting recovered two logical misses per run. No other accepted predictions changed by area or overlap.

| Screw bag measure | Single split | Recursive splits |
|---|---:|---:|
| Logical overlap out of 137 | 129 / 132 | 131 / 134 |
| Pooled logical Dice | 88.689 / 87.830% | 90.376 / 89.549% |
| Mean logical Dice per photo | 75.858 / 76.084% | 77.093 / 77.319% |
| Pooled structural Dice | 85.455 / 85.176% | 85.455 / 85.176% |
| Pooled combined Dice | 88.626 / 87.780% | 90.279 / 89.463% |

On logical photos 114 and 119 the predictions covered 117,465 of 145,614 and 108,939 of 137,913 annotated pixels respectively. These are large regions, so the pooled improvement depends heavily on two examples.

Each split abstains if any classification is less confident than the least confident training assignment at that node. Without this safeguard the detector also marked healthy box 034 and healthy bag 104. Bag structural Dice fell to 59.121 / 58.956% because pooled scores include healthy false positives. This sensitivity and the use of benchmark failures during development make independent evaluation important.

## Reproduce

The report reads saved overlap counts. Verification retrains the role networks and checks every candidate across eligible collections. Replacing verify with write regenerates an archive. The optional live runner fits the entire inspector separately.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.shared_roles_report
for seed in 42 7
do
  python -B -m normal_parts.shared_roles_report verify "$seed" "${roots[@]}"
  python -B -m normal_parts.shared_roles_live .artifacts/cross/screw_bag "$seed"
done
python -B -m unittest tests.test_shared_roles
```
