# Can a network learn where a part has the wrong length?

The [compact edit network](SITE_SET_EDIT.md) left 87 and 86 logical bag cases blank. A complete set of compact parts can accompany a missing, extra or incompatible elongated part. The previous length check [assigns detected lengths to expected lengths](normal_parts/axis_balance.py) and marks intervals between their ends. We tested replacing that assignment with a network trained to predict affected positions directly.

## What changed

We fit the existing [span detector](normal_parts/site_span_partner.py) on healthy training photos. It found two recurring lengths and 166 usable training photos at both seeds. After alignment, the median endpoints were 57 and 85 on a strip 106 positions long. These are learned values. The detector assumes two length modes and uses engineered alignment and candidate selection.

The new [strip network](normal_parts/site_span_edit.py) trains on lengths measured in the 60 healthy validation photos. These photos therefore participate in learning and cannot serve as independent validation. We randomly copy the partner's length, substitute a uniformly sampled length or leave the pair alone. For each member, the target covers precisely the positions between the original and modified endpoints. A shared encoder maps each length to a vector. A decoder receives that vector and the sum of the other members' vectors. It predicts one probability per position. Swapping the order of the inputs swaps the outputs.

The local control uses the same training draws and architecture with the context vector zeroed. It can recognize an unusual individual length. It cannot tell whether two individually familiar lengths should occur together. If both observations have the same length, either member could have been edited. We report three cutoffs because this ambiguity can spread probability across both members.

All variants keep the compact prediction if present. Otherwise they use the same material and detector checks for missing or extra parts. Only the remaining length comparison changes. The projection from strips to photo pixels uses the existing alignment grid and thickness template. These hybrid choices still need independent validation.

## Logical localization on screw bags

Pairs show seeds 42 and 7. Mean Dice includes zeros on all missed logical photos. Pooled Dice includes false positives on healthy photos.

| Length option | Pooled Dice | Mean Dice | Hits of 137 | Healthy alarms of 122 | Alarms on 82 physically damaged photos |
|---|---:|---:|---:|---:|---:|
| Compact only | 69.94 / 73.81% | 30.39 / 31.55% | 50 / 51 | 0 / 0 | 10 / 10 |
| Earlier assignment rule | 80.37 / 85.06% | 66.02 / 68.48% | 129 / 131 | 9 / 10 | 28 / 28 |
| Local at 0.25 | 79.97 / 84.72% | 48.20 / 50.87% | 89 / 99 | 7 / 30 | 25 / 43 |
| Local at 0.35 | 79.97 / 84.73% | 48.13 / 50.72% | 88 / 91 | 2 / 4 | 22 / 22 |
| Local at 0.50 | 79.89 / 84.67% | 46.01 / 48.64% | 87 / 90 | 2 / 3 | 22 / 22 |
| With partner at 0.25 | 80.30 / 85.07% | 65.40 / 68.96% | 129 / 131 | 10 / 10 | 28 / 29 |
| With partner at 0.35 | 80.29 / 85.06% | 64.50 / 68.14% | 129 / 131 | 8 / 9 | 26 / 28 |
| With partner at 0.50 | 80.09 / 84.86% | 55.67 / 58.68% | 122 / 122 | 6 / 8 | 25 / 26 |

At 0.25 the partner information added 40 and 32 hits over the local control. The learned comparison matched the assignment rule's hit counts. Neither method consistently beat the other on mean or pooled Dice. The relatively small pooled difference between the local and contextual models hides a large difference on individual photos. A structural alarm only means some pixels were marked.

A second fit removed healthy pairs farther than four median absolute deviations from either sorted endpoint, with a one-position scale floor. This kept 51 and 49 pairs. At 0.25 contextual mean Dice fell to 64.92% and 68.37%, with 15 and 10 healthy alarms. The local control flagged every healthy bag. We retained the untrimmed fit.

## Five-product replay

Only screw bags qualified for mobile discovery. The other four products kept the [signed pattern fallback](SITE_PATTERN_MASS.md). These are logical metrics on the same development benchmark, separate from the stronger hybrid detector.

| Mobile option | Pooled Dice | Mean Dice | Hits of 561 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|
| Compact only | 55.24 / 57.34% | 30.14 / 29.81% | 301 / 289 | 18 / 18 |
| Earlier rule | 58.96 / 61.75% | 38.84 / 38.83% | 380 / 369 | 27 / 28 |
| Local at 0.25 | 58.80 / 61.60% | 34.49 / 34.52% | 340 / 337 | 25 / 48 |
| With partner at 0.25 | 58.94 / 61.76% | 38.69 / 38.94% | 380 / 369 | 28 / 28 |
| With partner at 0.35 | 58.93 / 61.75% | 38.47 / 38.74% | 380 / 369 | 26 / 27 |
| With partner at 0.50 | 58.84 / 61.66% | 36.31 / 36.43% | 373 / 360 | 24 / 26 |

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_span_edit_check "$BAGS"
python -m normal_parts.site_span_edit_check "$BAGS" --trim
python -m normal_parts.site_set_route "${roots[@]}" --spans
python -m unittest discover -s tests -p 'test_site_*edit.py'
```

The [comparison](normal_parts/site_span_edit_check.py) reproduced the six neural variants' per-photo pixel counts at both seeds when retrained on cached measurements. The five-product table combines those records with previously computed predictions from the other collections.

A subsequent full run of `site_set_route --spans` from all five photo collections reproduced the printed aggregate results at both seeds. All six methods matched on pooled logical Dice, mean logical Dice, hit counts and healthy alarms to the reported precision. This verifies aggregate reproducibility on these collections. It does not check pixel identity.
