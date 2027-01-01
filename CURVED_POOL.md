# Does averaging surface predictions reduce sensitivity to training seeds?

The [two-model comparison](CURVED_CONSENSUS.md) recovered box 069 with seeds 42 and 7 but missed it with 13 and 29. Requiring two positive decisions discards all information from a model that falls just below its own limit.

We [train two groups of three networks](curved_pool.py) with six new seeds. Each group uses its first seed to discover the surface and shares the resulting healthy crops within the group. The networks use different parameter initializations, minibatches and synthetic marks. Both groups see the same photographs.

- **Average** takes the pixelwise mean of the three smoothed probability maps. Its alarm limit is the largest interior response of the mean map across all healthy training and validation crops. The outline follows the connected region above half the peak.
- **Vote** thresholds each network separately against its own healthy maximum. A pixel needs at least two votes.
- **Individual fits** provide controls for the same crops, training runs and calibration examples.

The first method allows several moderately confident networks to reinforce one another. The second method requires their final masks to agree. Existing warnings stay unchanged. These comparisons start with the two paired inspectors before inventory, outline or context review.

## Reproduction

Use the [ordered product roots](LIVE_INVENTORY.md). Each output row gives product, seeds, eligible photo count and either no qualifying surface or the healthy limits, maximum healthy test ratios and per-photo results. The four ratios are the three individual peaks and the average map peak, each divided by its own limit. The five pixel triples add the vote as a final option. Healthy photos below or at all limits are omitted.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m curved_pool 31 37 41 "${roots[1]}" "${roots[0]}" "${roots[@]:2}" | cmp - curved_pool_31.txt
python -B -m curved_pool 43 47 53 "${roots[1]}" "${roots[0]}" "${roots[@]:2}" | cmp - curved_pool_43.txt
python -B -m curved_pool_audit curved_pool_{31,43}.txt
python -B -m unittest tests.test_curved_pool tests.test_curved_consensus tests.test_surface_neighbors
```

The [audit](curved_pool_audit.py) checks eligible photo counts, threshold decisions, omitted healthy alarms and majority vote bounds. Each output row gives the starting inspector seed, surface model, number of pooled targets passed, pooled and mean structural Dice, physical overlap count and healthy alarm count.

## Results on damaged box 069

| Surface seeds | Individual alarm ratios | Average ratio | Highest healthy box average ratio | Average Dice on 069 | Vote Dice on 069 |
|---|---|---:|---:|---:|---:|
| 31, 37, 41 | 1.071, 0.480, 0.899 | 0.891 | 0.991 | 0% | 0% |
| 43, 47, 53 | 0.697, 0.676, 1.232 | 1.067 | 0.923 | 75.31% | 0% |

A ratio above one triggers a warning. The average ratio uses a separately calibrated average map. It can differ from the arithmetic mean of the three individual ratios. For the first group a healthy box exceeded the damaged box's score. Lowering its threshold enough to recover this damage would raise a healthy alarm.

Only seed 31 in the first group and seed 53 in the second raised individual warnings. Neither group had two positive masks to vote for the damage. In the second group the average covered 738 of 1,191 damaged pixels with 31 extra pixels. Neither group recovered the other six missed boxes. All 102 healthy boxes remained clear for each method.

These runs do not establish that increasing the number of models stabilizes localization. The two groups also have separate surface fits. Their difference cannot be attributed solely to the neural weights. Future experiments should separate changes in crop discovery, simulated training marks and network initialization.

Both groups qualified only on breakfast boxes. Across five products, all 20 comparisons retained the 15 pooled targets and kept all 575 healthy images clear. For starting inspector 42 the second group's average improved mean structural Dice from 74.92% to 75.10%. With starting inspector 7 it moved from 74.79% to 74.96%. Both gains came from the same single photograph.

A [controlled follow-up](CURVED_FACTOR.md) varied the artificial marks independently of neural initialization and minibatch sampling. Only the choice of marks changed the alarm decision in this four-run comparison.
