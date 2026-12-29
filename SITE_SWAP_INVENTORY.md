# Can counting visual patterns help find logical errors?

A locally plausible patch can still make an entire photo inconsistent. For example, an extra pin may look exactly like a normal pin. We tested whether supplying information about the rest of the photo helps a network rank the affected cells above healthy ones.

## How the experiment works

The [encoder](normal_parts/site_swap_inventory.py) represents each photo with a 64 by 64 grid of color and texture measurements. Each collection learns its own 24 recurring patterns from up to 32,768 healthy training samples. A patch can partly match several patterns. Averaging over groups of 4 by 4 patches gives a 16 by 16 map of local proportions. These patterns have no supplied names. Multiple patterns may describe the same physical part.

The first four inputs measure local differences from the healthy reference. The other 18 describe which cells contribute to unusual totals across the photo. We measure excess and shortage both separately and after accounting for correlations between patterns. For example, two colors might usually increase together. The network receives summaries independent of the order of the 24 patterns.

For each collection, the last 72 healthy training photos are reserved for simulated changes and excluded from reference fitting. We exchange a 4 by 4 block of cells between photos eight times per image, relocating the donor block half the time. Each network learns on four collections and evaluates the fifth with its own healthy references. The local control zeros the count inputs during training and evaluation. Both networks see identical edits and minibatch indices for a given seed.

The ordinary loss ranks edited cells above randomly sampled untouched cells in the same edited photo. The paired experiment adds comparisons against the same cells before editing, with the same number of optimizer steps. Raw alarms must exceed the maximum healthy validation score. The [agreement rule](SITE_SWAP_CALIBRATION.md) requires alarms at two or more of four window widths.

## Results across five held-out collections

Each pair shows seeds 42 and 7. Pooled Dice includes false positives on healthy photos. The mean includes missed logical cases as zero. A hit requires some overlap with the annotation. All results are standalone logical localization on the development benchmark.

| Inputs and training | Alarm | Pooled Dice | Mean Dice | Hits of 561 | Healthy alarms of 575 |
|---|---|---:|---:|---:|---:|
| Local | Raw | 14.64 / 14.63% | 7.86 / 8.01% | 121 / 123 | 10 / 11 |
| Local | Agreement | 23.41 / 23.26% | 10.28 / 10.03% | 125 / 124 | 5 / 5 |
| With counts | Raw | 19.03 / 25.54% | 13.18 / 15.90% | 138 / 156 | 15 / 17 |
| With counts | Agreement | 26.12 / 30.91% | 12.19 / 13.89% | 146 / 150 | 4 / 4 |
| Local, paired | Raw | 14.71 / 14.70% | 8.00 / 8.11% | 123 / 123 | 13 / 12 |
| Local, paired | Agreement | 23.59 / 23.32% | 10.31 / 10.06% | 124 / 122 | 2 / 2 |
| With counts, paired | Raw | 22.35 / 30.14% | 13.05 / 15.90% | 152 / 171 | 21 / 19 |
| With counts, paired | Agreement | 24.52 / 29.15% | 10.39 / 12.36% | 150 / 161 | 9 / 7 |

Without any neural scoring, thresholding the log of one plus the standardized local distance yields 14.91% raw and 22.60% with agreement.

## Where the counts helped

| Product | Local raw | Counts raw | Counts with agreement | Paired counts raw |
|---|---:|---:|---:|---:|
| Juice bottle | 13.92 / 14.81% | 50.07 / 50.53% | 47.27 / 47.34% | 51.44 / 52.28% |
| Breakfast box | 47.54 / 47.11% | 20.45 / 50.07% | 33.04 / 48.36% | 19.16 / 45.29% |
| Screw bag | 0.09 / 0.09% | 0.09 / 0.09% | 0.08 / 0.06% | 0.09 / 0.12% |
| Splicing connectors | 0.21 / 0.21% | 0.07 / 0.14% | 0.32 / 0.70% | 0.00 / 0.56% |
| Pushpins | 0.06 / 0.06% | 40.69 / 31.12% | 45.21 / 46.01% | 53.55 / 55.91% |

Paired raw predictions touched 31 and 30 of 91 pushpin cases despite pooled Dice above 53%. On boxes the result depended heavily on initialization. On bags the unpaired count model touched only one of 137 logical cases per seed. Choosing the most favorable raw cutoff using annotations for diagnosis still gave only 20.20% and 19.52% pooled Dice on bags. Threshold tuning alone cannot recover the missing information. A useful next test is whether representations of whole repeated parts can distinguish bags with similar surface colors but different inventories.

These experiments leave the stronger shared inventory detector unchanged. They do not establish blind generalization or meet the logical target.

## Reproduction

With the roots in the order shown, run each [evaluation](normal_parts/site_swap_inventory_check.py) in a separate process. Training cycles through collections in argument order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(juice_bottle breakfast_box screw_bag splicing_connectors pushpins)
python -m normal_parts.site_swap_inventory_check "${roots[@]}"
python -m normal_parts.site_swap_inventory_check "${roots[@]}" --paired
```

Each row reports pooled Dice, mean Dice, hits and healthy alarms. Each array alternates raw and agreement for distance alone, local 42, local 7, counts 42 and counts 7.
