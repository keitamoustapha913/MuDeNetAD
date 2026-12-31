# When one ingredient becomes scarce

Two breakfast boxes had plenty of slices but too little of another material. The old check looked for a color group's share to drop below half its smallest healthy share. In logical images 008 and 013 the ratios were 53% and 52% in the first run. A larger thumbnail made the ratios higher. The decision rule was the immediate problem.

## Learning from artificial shortages

Only breakfast boxes qualified under the existing region discovery procedure. Within each region, a small network sees the proportions of four learned color groups. These groups have no ingredient names. We randomly reduce one proportion, keeping a uniformly sampled fraction between zero and one, then rescale the proportions to sum to one. The network practices distinguishing these mixtures from real mixtures for 600 steps on 351 healthy boxes. The maximum score across those boxes and 62 healthy validation boxes sets the alarm threshold.

The extra check fills empty predictions only. It marks the learned region because the violation concerns the mixture as a whole. On 008 and 013 it recovered 39,606 of 40,509 and 36,838 of 37,250 annotated pixels respectively. Each prediction covered 51,890 pixels. Both seeds recovered both boxes. A second fit reproduced the recorded box decisions and counts.

## What the comparison establishes

On the latest archived predictions only these two boxes changed. Box logical Dice rose from 88.90% to 89.56% and from 88.98% to 89.64%. Mean logical Dice per box rose from 82.77% to 84.80% and from 83.56% to 85.59%. All 575 healthy images stayed clear. The [five-product summary](FIVE_PRODUCT_PROGRESS.md) includes the other scores.

Triggering below the entire healthy minimum raised 22 and 18 healthy alarms. In a separate check after inspecting the misses, moving the old cutoff from 50% to 55% also recovered both boxes without extra alarms. This benchmark cannot establish that a neural classifier is necessary. Its advantage here is learning a decision from healthy examples without picking that fraction from the failures.

The first report compares alternative checks at an earlier stage. The second applies them to saved counts after the additional texture check. Earlier stages still include the old rule. This replay does not establish that replacing it throughout the pipeline would preserve later results. The design used benchmark feedback and needs a blind evaluation.

## Reproduce from the repository root

Use the project Python environment with the extracted product folders and tracked earlier results.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.mixture_depletion "${roots[@]}" | cmp - normal_parts_mixture_depletion_results.json
python -B -m normal_parts.mixture_depletion_results "${roots[@]}"
```
