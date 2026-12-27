# Following the tip of an unfamiliar object

The [insertion network](SLOT_PAIR.md) often outlined the coloured body of an extra pin and stopped where the metal began. On damaged tray 051 the first run covered 758 of 968 marked pixels. Extending a straight line from the body recovered 78 more, while following the visible metal recovered 138 more.

## What changed

For an insertion already selected by the network and its background check, fit the normal shape to the network's unexpanded silhouette. This ignores differences in colour. Keep the previous mask unless the fit meets the same normal validation floor as the duplicate check. Look for a continuous bright extension relative to its surroundings in the aligned image. Require at least three quarters of the weakest normal validation response, as in the earlier surface check. Use the measured offset and the learned dimensions to draw the extension and retain the original mask.

This transfers the relationship between a familiar body and its tip to unfamiliar colours. The alignment, line search and acceptance rules are engineered. The network supplies the insertions and normal observations supply the shape, extent and calibration. Only the pushpin collection qualified for the earlier recurring slot model.

## Results

Fresh fits produced byte-identical candidate archives to the saved models for each seed. Each pair shows seeds 42 and 7 on the same 81 damaged trays.

| Method | Pooled structural Dice | Mean structural Dice per damaged tray |
|---|---:|---:|
| Previous insertion mask | 80.08% / 79.20% | 73.66% / 71.67% |
| Straight extension after shape match | 81.04% / 80.03% | 74.03% / 71.98% |
| Follow visible extension | 81.47% / 80.58% | 74.21% / 72.21% |

Both runs improved the outlines on 051, 052, 054, 060, 061 and 063. No other predictions changed. The 85% structural target remains open. The correction only expands existing warnings, leaving four complete misses in each run. Benchmark failures guided the change, so the results measure retrospective progress.

## Reproduce

Run from the repository root with the vision environment active. The first command uses saved candidate counts for both seeds and replays all five collections. The remaining commands refit the eligible collection from normal photos and rebuild the counts. The earlier collections use the saved predictions from the preceding experiments.

```sh
python -m normal_parts.slot_repair_results
folder=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.slot_repair_check .artifacts/five/pushpins "$folder" "$seed"
done
python -m normal_parts.slot_repair_results "$folder"
python -m unittest tests.test_slot_repair tests.test_slot_pair
```
