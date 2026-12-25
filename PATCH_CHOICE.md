# Can simulated defects predict the better boundary?

The [color check](PATCH_BALANCE.md) supplies two candidate masks for the same warning. One grows farther from a peak. The other requires stronger evidence. We want the choice to follow the normal examples available at training time.

## Experiment

For each product, the network learns from every third normal image. The next group of images supplies local background scores. We use the remaining third for simulated transfers, with three trials per photograph. The color reference uses the entire normal training set. Each trial copies an elliptical patch from a random location in a normal photograph to another normal view, softening its edge. We know the intended footprint of the edit, although some transfers can be visually indistinguishable from their surroundings.

The experiment compares two rules.

* **One choice per fit.** Pick the boundary with the highest mean Dice against simulated footprints.
* **A choice for each warning.** Compare the areas of the two proposed masks to the corresponding areas from simulated trials. In the two-dimensional space of log-transformed areas, take the nearest trials, using the square root of the trial count rounded up. Choose the better mean Dice among these neighbors.

Ties favor the tighter boundary. We keep only trials in which the wide mask is nonempty because both options are empty otherwise. The decision has no access to the true area of a test defect, the product name or the test split.

## What transferred to real defects?

Pairs show seeds 42 / 7. The two fitting runs chose the same boundary for each product when making one choice per fit.

| Product | Simulations producing a warning | Mean synthetic Dice, wider | Mean synthetic Dice, tighter | Choice |
|---|---:|---:|---:|---|
| Juice bottle | 127 / 115 | 45.8 / 42.8 | 50.2 / 51.3 | Tighter |
| Breakfast box | 137 / 134 | 67.0 / 65.3 | 63.2 / 62.3 | Wider |
| Screw bag | 36 / 82 | 52.1 / 54.2 | 50.9 / 53.2 | Wider |
| Pushpins | 60 / 56 | 62.7 / 66.6 | 44.9 / 49.6 | Wider |
| Splicing connectors | 72 / 66 | 50.7 / 50.1 | 45.9 / 46.3 | Wider |

The synthetic averages describe only trials with a warning. A warning can miss the transferred patch entirely. These numbers measure the preference between boundaries on simulated changes.

| Real benchmark | Pooled structural Dice | Mean structural Dice per damaged image | Structural misses | Good images flagged |
|---|---:|---:|---:|---:|
| Shared detector without patch checks | 60.76 / 61.37 | 21.34 / 20.26 | 275 / 285 | 11 / 7 |
| Always wider after color confirmation | 61.89 / 62.87 | 27.09 / 27.36 | 234 / 233 | 21 / 19 |
| Always tighter after color confirmation | 61.80 / 62.44 | 26.27 / 26.10 | 235 / 233 | 21 / 19 |
| One choice per fit | 61.83 / 62.79 | 26.97 / 27.01 | 234 / 233 | 21 / 19 |
| Choice for each warning | 61.88 / 62.78 | 26.95 / 26.92 | 234 / 233 | 21 / 19 |

Neither selector beat the fixed wider rule on pooled or mean structural Dice at either seed. The simulated pushpin result was particularly misleading. It favored larger highlights, but real pushpin structural Dice was 41.79 / 44.24 with wider boundaries and 44.88 / 46.65 with tighter ones. Choosing per warning left pushpin scores unchanged from the wider rule. The simulation transfers a patch of material, which does not capture every kind of physical damage. These results do not support adopting the learned selector as the default.

The per-warning comparison kept all five logical targets and four combined targets. All five structural targets remain open in the shared experiment. The development benchmark informed the design, so independent evaluation is still necessary.

## Verification

The [selector archive](normal_parts_patch_choice_results.json.xz) stores the simulated trial counts. Each independent refit must reproduce the color reference and all three calibration limits of the earlier experiment. The evaluation replays the selected option from archived pixel counts. The live wrapper is `AdaptiveFallback.learn(train, val, seed).predict(image)`. The wrapper keeps every nonempty prediction of the first detector.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_patch_choice tests.test_patch_balance tests.test_patch_compatibility
python -m normal_parts.patch_choice_results
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    for root in "${roots[@]}"; do
        python -m normal_parts.patch_choice_check "$seed" "$root" > "$out/$seed-${root##*/}.json"
    done
done
python -m normal_parts.patch_choice_results "$out" | cmp - <(xz -dc normal_parts_patch_choice_results.json.xz)
```
