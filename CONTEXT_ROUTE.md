# When the surroundings predict a component

The shared detector missed 72 / 70 of 108 logical connector defects at seeds 42 / 7. Recognizing the parts at either end does not tell us whether they connect to the right material, whether their attachment positions agree or whether the connection is intact.

## Selection from normal photographs

[ContextRoute](normal_parts/context_route.py) tests each recurring landmark. One encoder sees a grayscale patch around the landmark. The other sees a color histogram from outside all the patches. We train them to match views from the same photograph. A second fit randomly permutes the training histograms. Both models are evaluated on the correct normal validation pairs.

For each patch we calculate the fraction of other photographs' histograms that score below its own. Ties count half. We require the average to beat the shuffled fit by twice the standard error calculated across the real model's patch scores. This is a heuristic because the comparisons reuse the same photographs. We also retain the existing [direction check](normal_parts/paired_code.py). The median score for mismatched pairs must be negative and every actual pair must score above its absolute value.

We use the existing [linked scan](normal_parts/linked_scan.py) only if at least one link passes, the normal spatial model fits and its active links match exactly. Otherwise we retain the [previous detector](ADAPTIVE_ORIGIN.md). The selector receives no category name. A single link allows a patch and its surroundings to disagree. Two links and a stable intervening strip allow checks of attachment positions, spacing and the material between the ends. A network trained on normal texture helps distinguish absent material from material that changed color.

The context check is a new way to select an existing detector in the shared experiment. The underlying connector reasoning already existed. We measure the selection against the previous shared predictions and compare intermediate masks. The shuffled check alone cannot establish that the selector improved over the earlier direction check.

## Which products qualified?

At both seeds, the model accepted two links for connectors and one for juice bottles. Breakfast boxes, pushpins and screw bags retained their earlier predictions. No extra link was vetoed by the shuffled comparison in these runs. The following percentages are validation preferences for each accepted link. Landmark indices are assigned independently at each seed.

| Product and seed | Matched training | Shuffled training |
|---|---:|---:|
| Connector 42 | 83.76 / 84.24 | 43.53 / 48.16 |
| Connector 7 | 84.15 / 82.97 | 44.24 / 46.78 |
| Bottle 42 | 83.84 | 52.83 |
| Bottle 7 | 82.15 | 36.72 |

## Logical localization

Pairs give seeds 42 / 7. Mean Dice gives each defective photograph equal weight. Pooled Dice includes predicted pixels on clean photographs.

| Connector method | Pooled Dice | Mean Dice | Complete misses out of 108 |
|---|---:|---:|---:|
| Previous shared detector | 32.30 / 31.42 | 14.08 / 14.89 | 72 / 70 |
| Component and context | 28.24 / 26.83 | 17.66 / 16.96 | 61 / 62 |
| Add relative material coverage | 44.19 / 42.09 | 47.16 / 45.92 | 22 / 22 |
| Add assembly scale | 85.26 / 85.00 | 56.19 / 55.24 | 22 / 22 |
| Confirm attachment conflicts | 91.37 / 91.23 | 78.85 / 75.38 | 1 / 2 |
| Full path check | **94.04 / 94.09** | **84.06 / 83.70** | **1 / 0** |

Fourteen annotations cover the entire photograph. Excluding them while keeping the clean photographs leaves 94 defective cases. Pooled Dice then rises from 15.44 / 15.58 to 83.55 / 83.55 and mean Dice rises from 9.94 / 11.02 to 81.69 / 81.28. One of 119 clean connector photographs triggered an alarm at each seed, compared with zero / four previously. The remaining miss at seed 42 was a 90-pixel annotation on 007. At seed 7 the model covered 22 of those pixels.

For bottles, pooled Dice rose from 40.13 / 38.02 to 60.35 / 62.66 and mean Dice rose from 31.82 / 31.31 to 47.40 / 48.06. Clean alarms changed from two / four to five / one. A component can remain visible even as the liquid boundary moves. At seed 42, 20 completely missed bottle annotations in images 084 through 119 lie near the expected fill boundary.

Across all five products the shared detector improved from 75.11 / 73.92 to 86.62 / 86.27 pooled logical Dice. Mean logical Dice rose from 54.68 / 54.07 to 72.10 / 71.56. Both fits missed 48 of 561 logical cases, including 40 bottles. Clean alarms changed from 10 / 29 to 14 / 23 out of 575. The pooled figure combines pixels across categories. Bottles remain below target and pushpins remain just below at seed 7. The higher-performing hybrid detector and structural evaluation are unchanged.

## Reproducibility

An initial experiment using local cached landmark rows changed connector path counts on 84 / 53 images compared with the historical linked scan. Fresh landmark fits from original photographs matched the historical path counts for every logical and good connector and bottle image. The cache discrepancy's underlying source is unresolved. The evaluation command now always fits landmarks from the original photos. The archive uses fresh fits. Matching counts do not guarantee identical masks.

The selector is based on normal photographs. Benchmark errors informed the research and the earlier scan includes engineered thresholds and geometry assumptions. The results describe this development benchmark. Generalization to unseen products remains unverified.

Two fresh connector runs produced byte-identical reports at each seed. Run the following from the repository root in the project environment. Earlier decisions on products that abstain are replayed from archived pixel counts.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    for i in "${!roots[@]}"; do
        python -m normal_parts.context_route_check "$seed" "${roots[i]}" > "$out/${seed}_$i.json"
    done
    python - "$out" "$seed" <<'PY'
from pathlib import Path
import json, sys
d, seed = Path(sys.argv[1]), sys.argv[2]
group = {}
for i in range(5):
    group.update(json.loads((d / f"{seed}_{i}.json").read_text()))
(d / f"{seed}.json").write_text(json.dumps(group))
PY
done
python -m normal_parts.context_route_results "$out" | cmp - normal_parts_context_route_results.json
python -m normal_parts.context_route_results
python -m unittest tests.test_context_route tests.test_linked_scan tests.test_span_range tests.test_span_completion
```
