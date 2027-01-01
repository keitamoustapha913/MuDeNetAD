# Which end of the component is missing?

The [centered inspector](CONTEXT_PAIRS.md) left 63 of 81 physically damaged pushpin photographs without any correct overlap. Some damaged cells still contained enough color to count as occupied. The remaining piece was much smaller than the normal object. We tested how much of the missing portion can be inferred from that fragment.

## Learning from complete examples

We align normal components by their main connected patch and take a median image. Color spread locates the main body. An intensity threshold on the remaining pixels finds the connected, less colorful extension. No part name or supplied outline is used. The existing grid, alignment, brightness assumptions and synthetic cuts remain engineered.

The training code removes either end of the median component at different positions along its principal axis. It centers the visible part and turns it in five-degree steps. This yields 2,520 pairs of visible and missing shapes. The network learns to match each visible shape with a shifted, noisy version of itself while distinguishing other shapes. At inspection time it retrieves a matching fragment and projects the corresponding missing shape back into the cell. The control compares visible shapes directly.

Only cells with a surviving colored region smaller than the minimum of 132 pixels across healthy training and validation examples qualify. We fill empty predictions from the previous inspector. The comparison uses its saved per-photo counts. In two cases similar visible shapes pointed in opposite directions. We compared penalizing proposals outside the cell and adding similarity to the entire visible brightness pattern. These comparisons were motivated by benchmark errors.

## Results on 310 photos

Pairs are training seeds 42 and 7. Both independent evaluations produced identical candidate counts and overlaps for each method and seed.

| Comparison | Structural Dice | Mean structural Dice per damaged photo | Damaged photos with overlap |
|---|---:|---:|---:|
| Previous inspector | 43.66 / 42.00% | 14.43 / 13.61% | 18 / 18 |
| Neural shape matching | 50.50 / 48.58% | 22.95 / 21.95% | 27 / 27 |
| Also penalize crossing cell boundaries | 51.25 / 48.97% | 23.76 / 21.93% | 28 / 27 |
| Direct shape and brightness matching | 51.55 / 50.02% | 24.06 / 23.24% | 28 / 28 |
| Neural shape and brightness matching | 51.49 / 51.10% | 24.02 / 24.01% | 28 / 29 |

Brightness improved the neural results at both seeds. The neural embedding did not consistently outperform direct matching. The neural and brightness version kept logical Dice at 93.39% and combined Dice near 92.79% with no alarms on 138 healthy photos. Eleven images qualified. Most physical defects do not reduce the area of the colored component enough to trigger this check. The hybrid inspector is unchanged.

## Reproduce

Use the [local environment](LIVE_INVENTORY.md). The audit prints the previous seed, matching model, variant, logical and structural overlap counts, healthy alarms, pooled logical Dice, pooled and mean structural Dice and pooled combined Dice.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_completion_check .artifacts/five/pushpins | cmp - context_completion_results.txt
python -B -m context_completion_audit
python -B -m unittest tests.test_context_completion tests.test_context_pairs tests.test_context_cells
```
