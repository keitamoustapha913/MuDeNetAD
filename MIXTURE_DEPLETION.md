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

## Replacing both mixture decisions with a single early check

A follow-up experiment removes the fixed half-minimum rule and the late fallback from the replay. The neural classifier alone fires on changes in composition that can also arise from localized damage or material in the wrong place. An early compartment mask then prevents more precise predictions downstream. In box 047 at seed 42 the early network covered 83 annotated pixels out of 51,890 predicted. The more precise downstream prediction covered 1,495 out of 2,176.

For each color group we learn the mean and standard deviation of its log share on healthy training photos. We measure how far each group falls below its mean in standard deviations. The largest such shortfall seen on healthy training and validation photos sets the region limit. The new inspector requires the neural classifier and this shortfall check to agree on the same region. Neither check uses a product name, a fixed minimum color share or a fixed depletion fraction. The choice to require agreement is still engineered.

| Early check | Box logical Dice, seeds 42 / 7 | Box structural Dice | Healthy alarms per run |
|---|---:|---:|---:|
| Network only | 87.18 / 87.71 | 87.90 / 87.94 | 0 |
| Shortfall only | 88.81 / 88.88 | 85.00 / 85.05 | 1 |
| Both agree | 89.56 / 89.64 | 87.90 / 87.94 | 0 |

Shortfall alone found an extra damaged box (004) in both runs. It covered all 13,863 annotated pixels but marked 51,890 pixels and also marked 78,480 healthy pixels on good image 044. A future local check should investigate how the spatial distribution of the unusual colors differs in those two images.

The joint check reproduced the previous final overlap and predicted area for every one of the 1,568 images in both runs. Equal counts cannot prove pixel-for-pixel identity. Only breakfast boxes qualified for this check. All 15 pooled thresholds still pass. The new stage was freshly fitted, and the downstream replay reused saved measurements. Earlier reports retain their original default for reproducibility. Use the following commands with the roots above to run the replacement experiment.

```bash
python -B -m normal_parts.mixture_shortage "${roots[@]}" | cmp - normal_parts_mixture_shortage_results.json
python -B -m normal_parts.mixture_shortage_results "${roots[@]}"
```
