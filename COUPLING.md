# Does the wire reach its expected contact?

A reflection can hide the wire behind a transparent cover. A gap near the cover can also be harmless. Checking these two clues together recovered five missed damaged connectors in run A and three in B without flagging any additional healthy photos.

## What the network learns

The earlier paired-support detector finds repeated rows at both ends of a span. After alignment, the visible wire indicates which row is occupied in normal photos. We keep training pairs whose two ends agree. A small neural classifier learns to recognize occupied rows from the surface alone. At inspection time the opposite end predicts which row to check.

Different wire colors make the occupied window vary across good photos. We compare the color standard deviation of occupied and empty rows and use Otsu thresholding to locate the largest connected region of change. This gave a 275-pixel window. An earlier mean-color comparison gave only 39 pixels and achieved 68.15% and 67.01% mean structural Dice on connectors.

## How the detector decides

The endpoint check follows pixels similar in color to the span. On normal validation images the largest gap was four pixels and the greatest displacement from the nearest row was eight pixels. The joint rule requires exceeding a normal limit plus either a predicted vacancy or displacement over twice the normal limit. It projects the learned window and estimated gap back to the photo and includes the shifted wire for large displacements. Earlier nonempty predictions are preserved.

| Connector check | Mean structural Dice A / B | Complete physical misses A / B | Healthy alarms A / B |
|---|---:|---:|---:|
| Previous stage | 65.12% / 65.08% | 13 / 12 | 0 / 0 |
| Vacancy decision | 68.73% / 66.82% | 9 / 10 | 3 / 4 |
| Endpoint decision | 69.52% / 67.61% | 8 / 9 | 2 / 2 |
| Joint decision | 69.52% / 67.61% | 8 / 9 | 0 / 0 |

All controls share the opposite-end classifier and mask construction. The comparison isolates the decision rule. The joint check removed two false alarms from the endpoint control in each run. Both runs recovered photos 024, 025 and 030. Run A also recovered 026 and 028. Only connectors qualified under the earlier five-product paired-support check. Other products retain their prior predictions.

The matching-row assumption, color tracing, decision rule and mask extension remain engineered. The benchmark informed development, including the choice of footprint. Neither seed constitutes a blind test. See the [five-product results](FIVE_PRODUCT_PROGRESS.md) for the remaining misses.

## Reproduce

From the repository root with the vision environment active, set ROOT to the connector dataset directory. To regenerate the archive use a temporary output directory.

```sh
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.coupling_check "$ROOT" "$out" "$seed"
done
python -m normal_parts.coupling_results "$out"
```

Replay the committed overlap counts and audit both runs without retraining.

```sh
python -m normal_parts.coupling_results
python -m normal_parts.five_product_audit
python -m unittest tests.test_coupling
```
