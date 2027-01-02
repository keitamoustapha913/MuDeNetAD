# Can the first mark help locate a second one?

The [spot detector](SHARED_SPOT.md) chose one location per photo. On breakfast box 071 it highlighted 117 pixels, all correct, yet the annotation covered 550. Two separate marks explained the gap. Growing the first outline by four pixels covered only 164 correct pixels and highlighted 162 incorrect ones.

## How we taught the inspector

We adapted the earlier [paired mark experiment](COMPANION.md) to the shared inspector. The first 96 healthy breakfast box photos yielded 288 automatically discovered item crops. We used those crops to train two networks.

- **Learn the boundary.** Simulate dark marks on 1,200 patches, find their centers and train a pixel classifier using the generated masks. It compares each pixel with the center and surrounding surface at three scales. Accept a new outline for the first mark only if it includes every pixel of the old one.
- **Learn the relationship.** Draw 5,500 pairs of nearby patches and simulate the same damage on both. Pair the first edit with either the edited or unchanged second patch. Train a classifier to distinguish these examples using the inner and outer colors and their differences. The existing candidate search can reject simulated edits, so the final training count varies.

At inspection time we examine nearby dark spots between one and three times the initial search radius from the first mark. Among candidates accepted by the paired network, choose the one with the strongest color contrast. Keep only the intersection of its learned outline and its color mask. The search distance, ranking, containment and intersection rules remain hand designed. There is no guarantee the nearby spot belongs to the same item.

Earlier warnings pass through unchanged. The check can expand a spot warning but cannot start a warning on a previously silent photo.

## Did the network use the first mark?

We generated 1,400 pairs from healthy validation crops using seed 173. A pair can produce both an edited and an unchanged candidate. We also shuffled only the reference features and rescored the same candidates. Each pair of results below shows training seeds 42 and 7.

| Classifier | Edited neighbors accepted out of 1,101 / 1,099 | Unchanged neighbors accepted out of 792 / 785 |
|---|---:|---:|
| Candidate alone | 1,064 / 1,033 | 147 / 96 |
| Candidate and first mark | 1,058 / 1,043 | 33 / 30 |
| First marks shuffled | 629 / 587 | 32 / 37 |

The paired classifier accepted far fewer unchanged neighbors than the candidate alone. Shuffling reduced hits in both runs. These are simulated comparisons on selected patches. They do not measure false alarms per product.

## Results on real breakfast boxes

| Choice | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|
| Original color outline | 53.568 / 47.421% | 87.913 / 87.309% |
| Always replace with learned outline | 53.473 / 47.456% | 87.909 / 87.308% |
| Require containment | 53.650 / 47.639% | 87.914 / 87.313% |
| Containment and strongest nearby contrast | 54.006 / 48.081% | 87.914 / 87.311% |
| Containment and candidate classifier | 54.152 / 47.855% | 87.921 / 87.308% |
| **Containment and paired classifier** | **54.152 / 48.165%** | **87.921 / 87.321%** |

The paired classifier tied the candidate-only check in the first run. In the second, the candidate-only check added an unrelated area to photo 034. The contrast-only rule helped on 058 but added an incorrect region to 060 in both runs.

| Photo | Previous Dice | New Dice |
|---|---:|---:|
| 034 | 50.35 / 50.35% | 62.98 / 62.77% |
| 058 | Unchanged in run 42, 26.43% in run 7 | Unchanged in run 42, 38.40% in run 7 |
| 060 | 75.32 / 75.32% | 75.32 / 75.32% |
| 071 | 35.08 / 35.08% | 74.98 / 77.66% |

On 071 the final masks covered 406 / 438 correct pixels out of 550 and included 127 / 140 incorrect pixels. Only two and three photos changed. Neither run lost Dice on an individual photo. Both still missed every damaged pixel on 25 / 33 of 90 damaged boxes. Logical masks and healthy alarms stayed unchanged. Development used benchmark feedback. This small retrospective comparison leaves generalization unproven.

## Reproduction

Run from the repository root with the five extracted collections.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_repeat_mark_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_repeat_mark_${seed}.txt" -
done
```

The command refits the earlier inspector on eligible collections. Recorded runs used saved masks from before the spot check. They refit discovery, the spot classifiers and both new networks, then verified the spot baseline. A separate replay used saved centers and fitted networks. The other four products retained their archived scores after healthy eligibility checks.

The [seed 42](shared_repeat_mark_42.txt) and [seed 7](shared_repeat_mark_7.txt) reports use the [connector report format](SHARED_CONTACT_PATH.md). The validation comparison prints to standard error in the order edited hits, edited total, unchanged hits and unchanged total.
