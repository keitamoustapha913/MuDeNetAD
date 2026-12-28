# Can a full compartment still be missing an ingredient?

Yes. A compartment can look full when pale pieces take the place of darker pieces. Measuring how much area is covered can miss the change. We checked whether the mix of colors still looks familiar and whether the missing material appears somewhere else.

## What changed

The check runs only when the earlier detector leaves the image unmarked and has learned multiple material regions. Only breakfast boxes qualified in this experiment.

We sampled 1,024 patches at a time from good examples. We replaced groups of similar patches with other patches from the same region to simulate 1,800 cases of missing material. A small neural network learned to rank compartments by how much their color distributions resembled these simulations.

We require a clear lead over the second choice. If exactly one region has unusual values at the low end of its color measurements and the network picks it, the material classifier helps outline that region. Otherwise we check for an unexpected concentration of the selected material in a different region. It must exceed the strongest example seen in good validation images.

## What the comparison showed

| Breakfast box measure | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Pooled logical Dice | 85.10% → 87.23% | 83.71% → 87.18% |
| Mean logical Dice per defective photo | 77.05% → 83.58% | 75.87% → 83.44% |
| Logical photos with zero overlap | 6 → 0 | 7 → 0 |
| Pooled combined Dice | 85.45% → 87.07% | 84.28% → 86.93% |

Ranking alone added five and seven healthy alarms. Requiring exactly one unusual region gave the same initial outlines with or without neural agreement. The ranking helped direct the separate search for displaced material. That search recovered logical photo 044 in both runs, with 76.28% and 76.63% Dice. These comparisons do not establish that a neural ranker is necessary.

The final check changed only logical predictions. We replayed 126 and 133 previously empty breakfast box predictions using cached earlier stages. The other results carry forward unchanged. These are development results on the same images used to investigate errors. People chose the decision rules. A fresh end-to-end evaluation and an independent test remain separate checks.

## Reproduction

Run from the repository root with the five dataset paths set. Compare the neighbor_local and omission_move stages for both seeds.

```sh
python -m unittest tests.test_site_omission
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --omission
```
