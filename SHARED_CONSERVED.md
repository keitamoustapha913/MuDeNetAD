# Can the network learn what stays constant when parts move?

A washer can move from one corner of a bag to another. Its old location changes and so does its new location, but the bag still contains the same number of washers. The [previous experiment](SHARED_GROUP_REFERENCE.md) compared fixed locations. We now ask a neural network to find measurements whose **totals** stay stable even when individual locations change.

On all five products in both runs, training on intact photos made the network better at distinguishing healthy photos from artificial mixtures than either control. On real photos the improvement was uneven. **The network still cannot reliably count or outline loose parts.** This standalone experiment leaves the main inspector unchanged.

## What the network sees

Each healthy photo supplies a grid of 24 by 24 patches. The same small network turns each patch's color, texture and local contrast into eight numbers. We add the eight measurements over the whole photo. The network gets no coordinates, product name, list of parts or defect labels.

We train the network to keep those totals close across photos. Returning zeros everywhere would be an easy shortcut. A second training term encourages each measurement to vary at individual locations and discourages duplicate measurements. Nothing requires the numbers to be literal object counts.

Reordering already extracted patch vectors leaves the image score unchanged. Moving a real part can change shadows, boundaries and neighboring contrast. The test of permutation invariance does not establish invariance to those changes.

## Did the network learn from intact examples?

We fit each product on its first 96 healthy training photos by filename. The random control keeps the initial weights. The remixed control trains after independently shuffling photos at each location, keeping every location's original examples but breaking their associations. All three use intact training photos to estimate expected values after fitting.

On 305 separate healthy validation photos we independently shuffled the source photos for each four by four block of patches. This preserves the distribution at each location and the relationships within each block. We work on existing features so new seams cannot change their texture values. A mixture can still be plausible. This diagnostic tests dependence between regions, including lighting, without establishing which objects they represent.

Each entry shows seeds 42 and 7. AUROC here is the percentage of comparisons where a mixture scored higher than a healthy photo, with ties counting half. Chance gives 50%.

| Product | Random weights | Remixed training | Intact training |
|---|---:|---:|---:|
| Juice bottle | 23.97 / 15.78 | 3.40 / 2.95 | 87.04 / 85.63 |
| Breakfast box | 59.94 / 58.61 | 51.20 / 57.08 | 68.42 / 71.31 |
| Screw bag | 56.78 / 44.06 | 32.36 / 29.67 | 65.44 / 64.97 |
| Pushpins | 46.27 / 59.23 | 38.88 / 41.99 | 90.44 / 92.38 |
| Splicing connectors | 22.28 / 11.94 | 11.75 / 10.19 | 81.92 / 81.25 |

A score below 50% means mixing often made the totals look more ordinary. For example, averaging patches from several bottles can move the combined color closer to the dataset average.

## Does this help with real defects?

We score the squared distance between the totals and their healthy average. Each patch contributes the dot product of its deviation from the usual value at that location with the overall deviation. Contributions sum to the score. We highlight patches above one tenth of the largest contribution if the photo exceeds the highest healthy validation score. The adjusted version weights the totals using their regularized inverse covariance. The more permissive version uses the healthy 95th percentile.

The two percentage columns below give each product equal weight. Logical AUROC compares logical defects with healthy photos. Combined Dice measures pixel overlap across both defect types and includes false alarms. A hit means at least one correct pixel.

| Standalone model | Logical AUROC | Combined Dice | Logical hits / 561 | Physical hits / 432 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|
| Random | 61.24 / 59.87 | 17.68 / 13.98 | 77 / 105 | 44 / 85 | 0 / 77 |
| Remixed | 60.98 / 60.22 | 16.62 / 15.02 | 91 / 91 | 70 / 78 | 11 / 37 |
| Intact | 75.60 / 75.22 | 24.25 / 25.28 | 173 / 179 | 31 / 27 | 15 / 11 |
| Intact, adjusted | 78.28 / 78.14 | 19.69 / 21.06 | 203 / 195 | 76 / 77 | 41 / 22 |
| Intact, 95th percentile | 75.60 / 75.22 | 22.99 / 22.10 | 247 / 243 | 86 / 93 | 75 / 74 |

On screw bags, intact training raised logical AUROC from 60.66 / 59.28% with random weights to 72.93 / 70.50%. Only 3 / 1 logical defects cleared the strict threshold and overlapped the annotation. Lowering it recovered 14 / 9 more, yet logical Dice reached only 6.72 / 6.05%. Across products the looser threshold raised healthy alarms sharply. Breakfast boxes also ranked worse for logical defects with intact training than with remixed training in both runs.

The evidence favors improving the representation of individual parts before loosening thresholds. A patch can cover a fraction of a screw or several touching parts. A useful next test would compare totals of independently detected objects with totals of patches on the same bags. These are retrospective development results.

## Reproduce

From the repository root with the five datasets unpacked, run

```bash
for seed in 42 7
do
  python -m normal_parts.shared_conserved_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

[Seed 42](shared_conserved_42.txt) and [seed 7](shared_conserved_7.txt) give the seed, product, model, mixture AUROC, logical AUROC, structural AUROC, logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Scores are percentages. Both reports include adjusted controls.
