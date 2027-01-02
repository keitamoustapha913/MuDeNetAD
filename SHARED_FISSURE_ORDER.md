# Why the narrow cut detector changes between runs

Two labels assigned by clustering can trade places without changing the contents of either group. That happened here. Both runs found identical sets of 96 and 192 healthy training crops, down to the pixel and the order within each group. The smaller group came first for seed 42 and last for seed 7.

The [narrow cut network](SHARED_FISSURE.md) samples a list of crops by random index. When the groups exchange places, the same index can select a different item for the same artificial cut. Reversing the groups while keeping the seed fixed changed which defects and healthy items the model highlighted.

**Decision.** Keep the existing shared inspector. The experiment demonstrates a training sensitivity. It does not show that group order explains all variation between seeds or that combining models improves real inspections.

## What we compared

For each seed we trained two copies from the same initial weights, with the same simulated cuts, optimizer and update count. Only the order of the groups changed. Calibration used the same healthy photos for each method.

- Original and reverse use one copy each.
- Average, minimum and maximum combine the two pixel scores before repeating the original calibration and outline procedure.
- Learned uses a small neural network to combine the scores. It sees the lower and higher scores, the differences from each model's usual response at that position, and smoothed versions of both. It learns from clean crops and a fresh simulated cut per training crop. It raises a warning above the highest healthy score and outlines connected areas of positive smoothed evidence.

The learned features give the same answer when the two predictors exchange places along with their reference maps. This symmetry applies to the pair. It does not remove all variation from random initialization, sampling or arbitrary permutations of more than two groups.

## Held-out simulation

The remaining 255 healthy training photos supplied 763 crops, including 251 in one group and 512 in the other. We verified identical crop pixels in both runs. The same random sequence produced one cut per crop. These examples were withheld from this stage. They use the same type of simulated damage as training.

| Method | Clean crop alarms | Cuts reached | Mean Dice per edited crop |
|---|---:|---:|---:|
| Original | 1 / 0 | 639 / 654 | 62.799 / 64.209% |
| Reverse | 1 / 8 | 681 / 676 | 66.813 / 66.572% |
| Average | 0 / 2 | 679 / 671 | 67.672 / 66.219% |
| Minimum | 0 / 0 | 680 / 651 | 66.668 / 64.395% |
| Maximum | 2 / 7 | 657 / 685 | 64.161 / 66.470% |
| Learned | 0 / 3 | 659 / 654 | 58.153 / 63.212% |

Each pair shows seeds 42 and 7. A single correct pixel counts as reaching a cut. A miss contributes zero Dice. Averaging improved mean simulated Dice in both runs, but this did not carry over to real damage.

## Real breakfast boxes

The following totals cover 102 healthy and 90 physically damaged boxes. All methods kept the earlier warnings and reached all 83 logical problems. Only breakfast boxes qualified after checking the five collections.

| Method | Healthy box alarms | Damaged boxes reached | Mean structural Dice |
|---|---:|---:|---:|
| Before narrow cuts | 1 / 3 | 75 / 71 | 62.490 / 59.201% |
| Original | 1 / 3 | 76 / 72 | 63.333 / 59.952% |
| Reverse | 3 / 5 | 75 / 73 | 62.490 / 60.227% |
| Average | 1 / 5 | 75 / 73 | 62.490 / 60.226% |
| Minimum | 2 / 4 | 75 / 72 | 62.490 / 59.987% |
| Maximum | 1 / 6 | 76 / 73 | 63.333 / 60.204% |
| Learned | 2 / 5 | 75 / 72 | 62.490 / 59.973% |

In seed 42 the original order recovered box 055. Reversing the groups lost that detection and flagged two healthy boxes. In seed 7 the reversed order reached both 055 and 074 but added two healthy alarms. The learned combination added one and two healthy alarms compared with the original detector. These results rule out using the simulation score alone to select a replacement here.

## Verification and reproduction

We trained all four base networks on healthy crops, reloaded their weights for the comparison and reused saved predictions from the [landmark filter](SHARED_LANDMARK_FILTER.md). We compared the original masks with the archived narrow cut results and replayed the learned masks from saved response maps. The four ineligible collections retained their earlier reports. The evaluation is retrospective and covers two seeds.

The [seed 42](shared_fissure_order_42.txt) and [seed 7](shared_fissure_order_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). The [simulation rows](shared_fissure_order_challenge.txt) give seed, challenge, method, crop count, clean alarms, edited hits and mean edited Dice. To repeat with fresh networks and eligible prior predictions, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_fissure_order_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    2>"$tmp/$seed.log" | diff -u "shared_fissure_order_${seed}.txt" -
done
grep -h ' challenge ' "$tmp/42.log" "$tmp/7.log" | diff -u shared_fissure_order_challenge.txt -
```
