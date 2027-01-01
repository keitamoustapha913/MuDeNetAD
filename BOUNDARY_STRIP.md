# Can an edge network recover a missing strip of damage?

In the [combined replay](CONTEXT_RESCUE.md), 28 nonempty physical predictions scored below 50% Dice. Twenty marked less area than the annotation. The [voting study](CONTEXT_CONSENSUS.md) found little evidence for fixing empty masks with further changes to voting. This experiment targets undercoverage on existing masks.

## Learning which direction to inspect

At each candidate pixel the [network](boundary_strip.py) sees a line from the outside of a proposed outline toward its interior. The direction comes from the gradient of a smoothed binary prediction. Seventeen samples along the line describe membership, color relative to the line average and locally averaged color. This gives the classifier a consistent order regardless of the object's orientation. We examine a band three pixels wide on either side of the outline.

For each training seed we use 48 healthy photos each from bottles, breakfast boxes and screw bags, with ten crops per photo. The existing simulator paints artificial marks and perturbs their outlines. Some controls leave the crop intact and preserve its mask. We train a small neural classifier to recover the target at sampled pixels. A second fit uses shifted natural color regions on half the crops. The two fits share the source crops but draw separate perturbations after the first changed example.

The same fitted classifiers process all five collections. The outline networks never train on pushpins or connectors. The upstream detector already had healthy examples of each. We use its [archived seed 42 predictions](PAIRED_LIVE.md) before subsequent optional reviews, so this study starts with 29 weak nonempty physical predictions. Its results cannot be added to later gains without rerunning the combined pipeline.

## Why restrict growth?

With painted training and a 0.95 score cutoff, seed 42 improved 174 physical outlines and worsened 118. Mean physical Dice nevertheless fell by 0.229 points. Connector 001 started with 46 predicted pixels. The network added 89, of which only four were correct. Seed 7 added 95 with only four correct. A few severe errors outweighed many small improvements.

We examined growth limits of 1%, 2.5%, 5%, 10%, 20%, 30% and 50% on seeds 42 and 7. We chose to reject the whole expansion if added pixels exceed 10% of the original prediction. The classifier output is a score, with no probability calibration. The size limit is hand-designed and uses no product identities. It applies to the whole photo, so one large region could still hide excessive growth of a smaller one. Empty masks remain empty.

## Results on 1,568 photographs

The same 432 physically damaged photos contribute to every row. The last column measures the change in mean Dice on the same 29 weak outlines. These are percentage points. All other scores are percentages.

| Seed | Unrestricted mean physical Dice | Limited logical Dice | Limited structural Dice | Limited combined Dice | Limited mean physical Dice | Weak outline gain |
|---|---:|---:|---:|---:|---:|---:|
| Original | 74.923 | 92.782 | 88.579 | 92.364 | 74.923 | — |
| 42 | 74.694 | 92.796 | 88.694 | 92.388 | 75.010 | +0.502 |
| 7 | 74.630 | 92.798 | 88.672 | 92.388 | 74.991 | +0.282 |
| 13 | 74.658 | 92.802 | 88.710 | 92.395 | 75.072 | +0.314 |
| 29 | 74.581 | 92.802 | 88.694 | 92.394 | 75.001 | +0.456 |

Seeds 13 and 29 were run after choosing the limit. Both reproduced the direction of the pooled and mean improvements. The limited rule passed all 15 targets in all four fits. Unrestricted growth missed one target at seed 29. The gain in the overall mean came at a cost on some difficult cases. All four unrestricted versions gained more on the weak subset.

| Structural Dice | Starting masks | 42 | 7 | 13 | 29 |
|---|---:|---:|---:|---:|---:|
| Juice bottles | 86.903 | 87.172 | 87.099 | 87.183 | 87.164 |
| Breakfast boxes | 89.398 | 89.450 | 89.448 | 89.473 | 89.463 |
| Screw bags | 85.187 | 85.232 | 85.203 | 85.214 | 85.211 |
| Pushpins | 85.163 | 85.142 | 85.105 | 85.175 | 85.014 |
| Splicing connectors | 89.383 | 89.632 | 89.598 | 89.631 | 89.606 |

Pushpin mean physical Dice declined in every fit. Even the limited rule worsened 81 to 97 physical outlines per run. It remains optional. Seed checks on familiar development images cannot establish blind transfer. The next comparison should test whether local appearance can distinguish a small complete mark from a larger underfilled one, especially for pushpins.

## Reproduction

Run in the vision environment. The first command inside the loop measures all 12 variants. The second retrains only the selected network and checks the direct expansion against the recorded pixel counts for every photo.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7 13 29
do
    python -B -m boundary_strip_check "$seed" "${roots[@]}" | cmp - "boundary_strip_$seed.txt" || exit 1
    python -B -m boundary_strip_verify "$seed" "${roots[@]}" || exit 1
done
python -B -m boundary_strip_report
python -B -m unittest tests.test_boundary_strip tests.test_boundary_window tests.test_boundary_affinity
```
