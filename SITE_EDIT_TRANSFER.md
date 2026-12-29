# Can an inventory check learned on one product recognize replacements on another?

Normal bags have four detected compact parts. One breakfast compartment has three. A model trained to recognize four parts can mistake a healthy group of three for a problem. We tested whether the difference from a product's usual inventory transfers more reliably.

## What moved between products?

Each collection learns its own detector and a two-way split of healthy appearances. We use the probability of belonging to the first group as the common input. The [edit network](normal_parts/site_edit_transfer.py) trains on simulated removals, additions and replacements in healthy groups from the source. It sums learned item features and subtracts the typical sum for an intact set. On the destination we replace that reference with its healthy training average and keep the weights fixed. We average predictions over both possible names for the two groups. Healthy validation photos set the replacement threshold.

Only the replacement decision varies in the comparison. All methods use observed counts for additions and removals, the same surplus outlines, and the same prior material alarms on boxes. A replacement marks the enclosure on bags or the learned compartment on boxes if all centers lie inside. The separate bag length model is excluded from this two-product comparison.

## Transfer in both directions

Values are pooled logical Dice at seeds 42 and 7. Healthy false positives count against the score.

| Replacement check | Train on boxes, inspect bags | Train on bags, inspect boxes |
|---|---:|---:|
| Total count only | 33.42 / 36.24% | 80.15 / 80.18% |
| Original network on absolute sums | 60.61 / 65.67% | 85.25 / 79.35% |
| Centered network with shuffled source groups | 69.67 / 34.65% | 86.11 / 79.33% |
| Sum category probabilities and compare to healthy median | 69.67 / 73.81% | 86.11 / 82.41% |
| Centered network | 69.94 / 73.81% | 86.11 / 82.41% |
| Centered network averaging both orders | 69.94 / 73.81% | 86.11 / 82.41% |

Centering improved on absolute sums in both directions. The direct category sum matched the centered network on boxes and nearly matched it on bags. The evidence supports learning stable part identities. It does not establish an advantage for neural replacement reasoning over counting those identities. Mean logical Dice on bags remained 30.39 / 31.55% in this compact-only study.

## Five-product logical replay

The optional transfer route keeps the [length and connector checks](SITE_LINK_EDIT.md) and tries regional discovery on collections that declined both. It requires exactly one mobile source per seed. Bags supplied healthy sets, boxes qualified as the destination, and bottles and pushpins retained the pattern fallback. The route uses no product names.

| Method | Pooled Dice | Mean per logical photo | Overlap out of 561 | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|
| Previous route | 71.44 / 73.24% | 50.23 / 51.07% | 419 / 422 | 26 / 26 |
| Add regional material and count checks | 76.59 / 78.29% | 54.11 / 54.74% | 427 / 430 | 23 / 23 |
| Also check replacements with category sums | 77.94 / 78.79% | 55.19 / 55.46% | 433 / 433 | 23 / 25 |
| Also check replacements with centered transfer instead | 77.94 / 78.79% | 55.19 / 55.46% | 433 / 433 | 23 / 25 |

Most of the gain came from adding the existing regional detector. Replacement checks added six and three cases with overlap, at the cost of two more healthy alarms in the second run. The replay uses cached predictions for unchanged paths. It remains below 80%, uses engineered discovery and outline rules, and was developed on a familiar benchmark. It leaves the audited hybrid detector unchanged.

## Where errors remain

We refit regional discovery and the transfer checks from the breakfast photos. Every per-photo count record matched the cached evaluation for all six methods at both seeds. The source probabilities were recomputed from cached healthy bag descriptors. The table shows the centered route including length checks on bags.

| Collection | Pooled logical Dice | Complete misses | Healthy alarms |
|---|---:|---:|---:|
| Juice bottles | 52.64 / 52.63% | 62 / 62 | 1 / 1 |
| Breakfast boxes | 86.11 / 82.41% | 4 / 6 | 0 / 2 |
| Screw bags | 80.30 / 85.07% | 8 / 6 | 10 / 10 |
| Splicing connectors | 95.39 / 95.33% | 13 / 13 | 0 / 0 |
| Pushpins | 54.34 / 54.37% | 41 / 41 | 12 / 12 |

Bottles and pins account for 103 of 128 complete misses in each run. Bottles also have the most incorrectly labeled pixels, about 2.86 million per run. This makes the fallback's ability to recognize incompatible parts and their expected positions a higher priority than further tuning of the binary replacement decision.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_edit_transfer_check "${roots[2]}" "${roots[1]}"
python -m normal_parts.site_set_route "${roots[@]}" --transfer
python -m unittest discover -s tests -p 'test_site_edit_transfer.py'
```
