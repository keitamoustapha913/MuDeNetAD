# What changed when two foods were mixed?

The shared detector found scattered patches of the wrong food in each compartment. When two foods were thoroughly mixed, the benchmark marked the entire affected area. The new check asks whether each region contains some of its usual material and some of its neighbor's.

We learned the normal proportions from automatically discovered regions. We simulated partial exchanges using measurements from normal photographs. One-way transfers, complete replacements and unrelated contamination provided counterexamples. A small classifier scores each pair. The cutoff lies halfway between the highest normal validation score and the median simulated mixture score. Transfer in both directions must also exceed the normal validation limit. We highlight the two regions together with pixels assigned to either material. Only breakfast boxes selected the material strategy.

## Shared detector results

Each pair gives percentages for seeds 42 / 7. We used the [fresh five-product fits](normal_parts_body_refit_results.json) and replayed the [material predictions](normal_parts_material_exchange_results.json) for the changed branch.

| Product | Logical Dice | Combined Dice | Structural Dice |
|---|---:|---:|---:|
| Juice bottle | 82.18 / 83.79 | 76.52 / 78.02 | 27.00 / 29.90 |
| Breakfast box | 85.51 / 84.80 | 84.44 / 82.58 | 80.73 / 74.68 |
| Screw bag | 96.58 / 96.32 | 95.65 / 95.28 | 31.71 / 28.65 |
| Pushpins | 88.20 / 87.80 | 87.53 / 87.16 | 44.42 / 45.48 |
| Splicing connectors | 94.04 / 94.09 | 90.31 / 91.48 | 30.26 / 38.49 |

The change affected only eight damaged boxes at both seeds. Combined Dice rose from 79.75 / 78.01 and structural Dice from 55.23 / 51.20. Mean structural Dice per damaged box rose from 16.77 / 17.76 to 20.40 / 21.32. Complete misses stayed at 64 / 62 of 90. Large defects dominate pooled scores. The [full hybrid detector](FIVE_PRODUCT_PROGRESS.md) remains stronger. Test failures informed development, so these results need independent evaluation.

## Check the evidence

Run these commands from the repository root. The first reports differences against the earlier component replay. The second includes controls and the selected calibrated_union result.

```bash
python -m normal_parts.body_refit_results
python -m normal_parts.material_exchange_results
python -m unittest tests.test_material_exchange tests.test_body_refit tests.test_separate_body
```

To rebuild the archives from photographs, use the local dataset paths below.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    for root in "${roots[@]}"; do
        python -m normal_parts.body_refit_check "$seed" "$root" > "$out/$seed-${root##*/}.json"
    done
    python -m normal_parts.material_exchange_check "$seed" .artifacts/cross/breakfast_box > "$out/$seed.json"
done
for name in body_refit material_exchange; do
    python -m "normal_parts.${name}_results" "$out" | cmp - "normal_parts_${name}_results.json"
done
```

## Checking large alarms against visible items

Fresh integrated fits with `--exchange` matched all three pixel counts in the mixture replay on all 275 breakfast-box photographs at each seed. We then asked whether a whole compartment should be marked when the detector can still locate most of its contents.

The [inventory check](normal_parts/material_guard.py) uses the existing landmark detector and a classifier trained on normal examples. When exactly one item appears absent and the classifier passes its learned confidence limit, the detector highlights the estimated vacancy and keeps other alarms outside the region. When all expected items are present, the selected rule shrinks an alarm only if another marked area remains.

| Policy | Logical Dice | Combined Dice | Structural Dice | Structural misses |
|---|---:|---:|---:|---:|
| Mixture model | 85.51 / 84.80 | 84.44 / 82.58 | 80.73 / 74.68 | 64 / 62 |
| Localize vacancies | 86.58 / 85.85 | 85.25 / 83.35 | 80.73 / 74.68 | 64 / 62 |
| Also clear every complete inventory | 86.58 / 85.85 | 85.91 / 84.60 | 83.54 / 79.40 | 65 / 63 |
| Keep unsupported warnings | 86.58 / 85.85 | 85.25 / 83.97 | 80.73 / 76.97 | 64 / 62 |

The selected last row narrowed two missing-item alarms at both seeds. It also removed excess area from one damaged box at seed 7. Both runs retained all logical overlaps and the same clean predictions. Clearing every complete inventory erased the only overlap on damaged box 003. Its broad warning still needs a precise location. These changes apply to the material branch alone.

Fresh integrated fits with `--guard` matched all three pixel counts on every photograph at both seeds. Separate inventory fits produced byte-identical [reports](normal_parts_material_guard_results.json) when repeated at each seed. To reproduce them and compare the selected policy with an integrated fit, use the same environment as above.

```bash
out=$(mktemp -d)
mkdir "$out/live"
for seed in 42 7; do
    python -m normal_parts.material_guard_check "$seed" .artifacts/cross/breakfast_box > "$out/$seed.json"
    python -m normal_parts.body_refit_check "$seed" .artifacts/cross/breakfast_box --guard > "$out/live/$seed.json"
done
python -m normal_parts.material_guard_results "$out" | cmp - normal_parts_material_guard_results.json
python -m normal_parts.material_guard_results --live "$out/live"
python -m unittest tests.test_material_guard
```
