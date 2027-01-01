# Can the network learn which appearances occur too often?

The [masked inventory](MASKED_INVENTORY.md) predicts the distribution of a missing region from its neighbors. That makes rare appearances surprising even when they are compatible with the rest of the product. We tested a different training objective. Given a partly corrupted set of appearance counts, estimate the excess fraction of each observed type.

This standalone experiment receives only normal training photos, with a separate fit per collection and no product identifier or supplied component positions. It does not use or change the hybrid inspector.

## Training and controls

We reuse the 32 by 32 patch grid, 32 learned appearance types and 16 regions. Each region is either a square or a [learned group](MASKED_PARTITION.md) of positions that vary similarly in healthy photos. A group can include disconnected parts of an image.

The [network](count_repair.py) sees examples made by mixing selected regions with corresponding regions of a different normal photo. In half the draws the donor regions are randomly permuted first. We supervise the positive increase of each type relative to the original counts. For observed fraction p, positive increase e and output logit z, the loss is p times softplus(z) minus e times z. This weights a binary classification target e/p by the observed frequency and also handles absent types without division.

The local decoder sees its region's identity, normalized count deviations and square roots of observed proportions. The global decoder also receives a 32-dimensional representation of all 16 regions. Both use the same initial weights and synthetic draws within each seed. We score each patch by its type's logit, smooth over three by three patches and calibrate the peak cutoff on healthy validation images. Growth keeps connected pixels above the validation 95th percentile when connected to a score above the maximum validation peak. The [report](count_repair_report.py) verifies the original training and validation diagnostics and checks the pixel totals against the paired reference.

## Does changing context change the score?

For each healthy validation photo we keep one learned region fixed and replace all other regions with those of the previous validation photo, wrapping around. We measure the predicted excess mass of the unchanged region. The [intervention](count_repair_pairs.py) repeats this for all 16 regions. The local decoder tied on every comparison. The table shows how often the global decoder assigned more excess to the mismatched context, giving half credit for ties.

| Product | Seed 42 | Seed 7 |
|---|---:|---:|
| Juice bottles | 81.02% | 82.76% |
| Breakfast boxes | 59.58% | 55.04% |
| Screw bags | 64.90% | 62.92% |
| Pushpins | 70.56% | 65.94% |
| Splicing connectors | 78.54% | 71.77% |

All ten fits reacted to the surrounding regions. Shared lighting, motion or other photographic cues could explain some of the effect.

## Logical localization with learned groups

Each pair gives seeds 42 and 7. All three methods use the same connected growth rule. The first column uses the prior [masked prediction and excess calculation](MASKED_EXCESS.md). Scores are pooled logical Dice percentages.

| Product | Previous excess | Local repair | Global repair |
|---|---:|---:|---:|
| Juice bottles | 26.08 / 34.47 | 34.90 / 35.86 | 32.00 / 34.93 |
| Breakfast boxes | 50.03 / 51.54 | 57.26 / 58.56 | 62.55 / 60.77 |
| Screw bags | 0.00 / 0.00 | 0.85 / 0.00 | 0.00 / 0.11 |
| Pushpins | 45.50 / 48.58 | 3.73 / 20.79 | 0.50 / 5.84 |
| Splicing connectors | 46.66 / 51.77 | 37.11 / 38.03 | 62.37 / 41.95 |
| All five | 33.64 / 36.73 | 31.05 / 32.67 | 37.01 / 31.43 |

The global model improved breakfast localization over both alternatives in both runs. Its mean logical Dice per breakfast photo rose from 26.35 / 27.48 to 36.01 / 34.39. A separate fit through the standalone prediction class reproduced all three breakfast metrics and counts at seed 42. The model failed on freely moving bags, and the large pushpin regression precludes adoption. Across the five collections, global repair touched 108 / 129 out of 561 logical cases and raised 0 / 3 healthy alarms among 575 normal images. Performance on the context test alone is a poor criterion for choosing the detector.

With square regions, global repair reached 32.23 / 27.06 logical Dice and 30.58 / 25.02 combined Dice. Learned grouping improved those scores at both seeds. It reached 34.90 / 29.35 combined Dice and 16.34 / 16.04 structural Dice. This standalone method falls far short of the five-product targets.

## How much information is lost before localization?

For diagnosis only, we use each true logical mask to choose the best possible binary label for each region and appearance type. The [calculation](count_repair_bound.py) sorts groups by the fraction of their pixels inside the defect and tries all prefixes. At an optimal Dice score d, adding any excluded group with fraction above d/2 would improve Dice. Removing any included group below d/2 would also improve Dice. This establishes the optimum over these tied binary decisions.

The [independent grid check](count_repair_grid.py) allows a different binary decision at every patch. Both checks use nearest-neighbor cells on the inspection grid. Values below are mean per-photo optima over all 561 logical cases. They are diagnostic scores using the answers. They are **not** predictions or bounds on the smoothed and interpolated output.

| Product | Learned group and type, 42 / 7 | Individual 32 by 32 cells | Individual 64 by 64 cells |
|---|---:|---:|---:|
| Juice bottles | 74.32 / 73.55 | 91.36 | 94.84 |
| Breakfast boxes | 84.53 / 82.20 | 94.06 | 96.94 |
| Screw bags | 63.70 / 61.92 | 83.88 | 91.77 |
| Pushpins | 54.44 / 54.46 | 77.96 | 86.89 |
| Splicing connectors | 63.65 / 63.51 | 87.78 | 93.45 |

Physical defects are even more sensitive to resolution. Across 81 damaged pushpin photographs, the independent grid optimum averaged 53.35%, 71.89% and 84.91% at sides 32, 64 and 128 respectively. Grouping and coarse resolution both lose spatial detail. Neither explains the entire gap between achieved scores and these optima. The evidence favors retaining individual patch features while using the group only for context. The current grouping cannot directly distinguish identical appearances at different positions within a group.

## Reproduction

Run in the vision environment. Each result file lists learned grouping then squares, with seeds 42 then 7 per grouping. The intervention files give sample count, higher scores after swapping, ties and the two mean excess estimates. Logical bound files list independent cells followed by square and learned groups for each seed. The report prints intervention win rates and mean changes in percentage points, then pooled and mean Dice, defects touched, peaks inside defects and healthy alarms.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for root in "${roots[@]}"
do
    name=${root##*/}
    for mode in learned square
    do
        for seed in 42 7
        do
            python -B -m count_repair_check "$mode" "$seed" "$root"
        done
    done | cmp - "count_repair_$name.txt" || exit 1
    python -B -m count_repair_pairs "$root" | cmp - "repair_pairs_$name.txt" || exit 1
    python -B -m count_repair_bound "$root" | cmp - "repair_bound_$name.txt" || exit 1
    python -B -m count_repair_grid "$root" | cmp - "repair_grid_$name.txt" || exit 1
done
python -B -m count_repair_report
python -B -m unittest tests.test_count_repair tests.test_masked_inventory tests.test_masked_partition tests.test_masked_excess tests.test_masked_ablation
```
