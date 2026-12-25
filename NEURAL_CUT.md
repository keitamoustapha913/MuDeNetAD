# Reading a material level from normal examples

The [context route](CONTEXT_ROUTE.md) left 40 logical bottle defects with zero overlap at each seed. At seed 42, 20 of the missed annotations ended or began near the normal liquid level. A large part of the liquid can remain present when its level is wrong.

## What was already available

The [partial context model](normal_parts/partial_context.py) was previously evaluated separately. We now apply it when exactly one learned landmark passes the shared context selection. Only juice bottles qualified at both seeds. The other four products retain the archived shared predictions. No product name or fill coordinate enters the fit.

A second crop checks whether a local pattern agrees with the surrounding product. A template search checks where the pattern sits inside its parent component. Another network learns the identity of entire components and compares their positions after correcting for camera movement. The existing [boundary estimate](normal_parts/context_boundary.py) looks along the axis where the normal landmarks are most spread out. It searches away from those landmarks for a change in color variation between product variants. It then projects each color profile onto a direction estimated separately for each variant.

## What the new neural comparison learns

[NeuralCut](normal_parts/neural_cut.py) uses the same discovered transition as a source of examples. It ignores the immediate boundary, where normal movement makes labels ambiguous. Samples from opposite sides teach a small network to recognize the two materials using only three color values. The classifier is shared across variants. It receives neither the sample's position nor the variant identity.

For each profile we choose the split with the highest likelihood under the assumption that one material precedes the other. The median normal split defines the expected level. The full normal range defines the tolerated movement. The network inferred a median of 157 pixels at both seeds with normal ranges of 13 / 14 pixels. The projection method inferred 156 / 155 with ranges of 16 / 16. The same visibility, histogram and silhouette checks apply to both. Decisions to replace masks for missing, exchanged or displaced whole components remain fixed across the comparisons. These decisions can depend on the original boundary check.

On validation samples taken from the two training bands, classifier accuracy was 99.95% at both seeds. Randomly shuffling the side labels gave 50%. This measures separation of the sampled sides, not accuracy on defective photographs.

## Bottle results

Pairs give seeds 42 / 7. Pooled logical Dice includes predictions on 94 good photographs. Mean Dice gives all 142 logical defects equal weight. The last column counts 94 physically damaged photographs that triggered logical masks. This is a separate diagnostic and does not measure structural Dice.

| Method | Pooled logical Dice | Mean logical Dice | Complete misses | Logical alarms on physical damage |
|---|---:|---:|---:|---:|
| Previous shared detector | 60.35 / 62.66 | 47.40 / 48.06 | 40 / 40 | 12 / 13 |
| Check second crop | 72.91 / 74.20 | 56.06 / 56.45 | 31 / 30 | 12 / 12 |
| Check inner pattern | 74.44 / 76.00 | 63.20 / 63.64 | 21 / 21 | 13 / 14 |
| Add projected boundary | 76.84 / 78.13 | 77.14 / 76.77 | 1 / 2 | 23 / 24 |
| Also check registered component identities | 82.18 / 83.79 | 82.36 / 83.41 | 0 / 0 | 24 / 24 |
| Replace projected band with neural band | 82.13 / 83.78 | 81.90 / 83.20 | 0 / 0 | 30 / 28 |
| Replace with shuffled-label control | 79.91 / 81.71 | 68.42 / 70.28 | 20 / 19 | 14 / 14 |
| Require both band detectors to fire | 82.18 / 83.79 | 82.36 / 83.41 | 0 / 0 | 23 / 22 |
| Both plus two of five strips | **82.18 / 83.79** | **82.36 / 83.41** | **0 / 0** | **22 / 21** |
| Both plus three of five strips | 82.18 / 83.75 | 82.36 / 82.75 | 0 / 1 | 17 / 16 |
| Both plus four of five strips | 82.05 / 83.72 | 79.86 / 82.12 | 4 / 2 | 16 / 16 |
| Both plus all five strips | 81.35 / 83.19 | 77.39 / 77.95 | 7 / 9 | 14 / 14 |

A local appearance change can resemble a level change in the central profile. The final check divides the learned silhouette width into five strips and estimates the neural cut in each. We require at least two strips to show displacement in the same direction beyond the normal tolerance. We keep the original projected mask if this check and both central alarms pass. Otherwise the detector falls back to inner pattern, paired crop or earlier predictions. This retained logical scores and reduced alarms on physical damage by two / three relative to registered masks. All methods flagged five / one clean bottles. Removing a logical alarm on a physically damaged image does not establish that the structural detector can recover that damage.

## Shared logical results after two-strip confirmation

| Product | Pooled Dice | Mean Dice per defect | Misses |
|---|---:|---:|---:|
| Juice bottle | 82.18 / 83.79 | 82.36 / 83.41 | 0 / 0 |
| Breakfast box | 85.33 / 83.87 | 81.27 / 81.04 | 0 / 0 |
| Screw bag | 95.61 / 95.35 | 83.46 / 83.48 | 3 / 3 |
| Pushpins | 80.85 / 79.67 | 70.96 / 67.22 | 4 / 5 |
| Splicing connectors | 94.04 / 94.09 | 84.06 / 83.70 | 1 / 0 |
| Across all images | 89.65 / 89.33 | 80.94 / 80.50 | 8 / 8 |

Before the single-link checks, mean logical Dice was 72.10 / 71.56 across 561 logical cases and complete misses were 48 / 48. Alarms on 575 clean photographs stayed at 14 / 23. The pooled figure sums pixels across products. Only pushpins remain below the per-product logical target at one seed. The existing hybrid system is separate. This experiment makes no new claim about combined or structural localization.

The gains in logical Dice come from integrating the earlier partial-context checks. Neural confirmation reduced cross-activation on physical defects. The single-transition assumption, sample bands and strip voting remain engineered. The two-strip rule was chosen after comparing benchmark results. Training used normal images, but independent generalization remains open.

## Reproduce

For live inference pass `refine_single=True` to `ContextRoute.learn`. The evaluation below uses the archived context selection, refits landmarks and the single-link checks from the original photos and replays earlier predictions. Repeated refits produced byte-identical reports at each seed. The tests compare the four original proposal counts on all 330 bottle images per seed with the historical archive.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.neural_cut_check "$seed" "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.neural_cut_results "$out" | cmp - normal_parts_neural_cut_results.json
python -m normal_parts.neural_cut_results
python -m unittest tests.test_neural_cut tests.test_context_route tests.test_context_boundary tests.test_partial_context tests.test_role_exchange
```
