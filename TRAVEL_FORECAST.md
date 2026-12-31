# Can normal images teach the inspector when to include a package edge?

The [relative travel review](TRAVEL_SUPPORT.md) included a nearby edge when the gap was smaller than a typical component radius. The [forecast reviewer](forecast_inspector.py) replaces that radius comparison with a learned estimate of how far an unseen part might travel. This changes one spatial decision. The silhouette extraction, broad warning decision and initial detector still contain engineered rules.

## Learning without real defects

Each of 114 complete normal views supplies its nearest observed component distance to each of four silhouette edges. For a training exercise we hide the nearest view, subsample other views without replacement and ask how far the hidden example extends past the closest visible observation. The network gets the seven gaps between the eight closest remaining observations. It never gets a side identifier or the distance to the edge.

For each side we train on the other three directions. The network estimates the median and 95th percentile of the hidden distance using quantile loss. The proposed decision includes the whole remaining gap when the upper forecast reaches the silhouette edge. Otherwise the estimated boundary stays at the observed limit. This decision still assumes a binary choice between the two boundaries.

## What changed on the benchmark?

The same discovery code ran across all five products. Only screw bags qualified. The [audit](travel_forecast_audit.py) verified the same 48 warning areas per seed and matched the original range control. All comparisons retain the neural model that removes visible parts.

| Method | Logical Dice on bags at seed 42 | Seed 7 |
|---|---:|---:|
| Original integrated inspector | 92.85% | 92.79% |
| Observed positions only | 94.21% | 94.14% |
| Extend by the median forecast | 91.73% | 91.18% |
| Extend by the upper forecast | 89.41% | 89.47% |
| Include only reachable edges | 95.82% | 95.75% |

The reachable-edge decision matched all 48 previous radius-based count triples in each run. Both improved 47 outlines and reduced Dice on bag 113 compared with the original inspector. The five-product combined Dice scores remained 93.23% and 93.15%. All 15 pooled targets passed at both seeds. The previous [full vacancy verification](VACANT_AREA.md#completed-full-inspector-verification) evaluated a different method.

## How much did the network contribute?

A control uses the 95th percentile of the training distances without looking at the seven gaps. A second alternative estimates an adjustment from the 95th percentile of residuals when each of the three source directions is in turn held out from fitting. Each comparison uses 1,024 resampled exercises per evaluation direction. Rows summarize the four directions equally. These exercises reuse the same normal photos. They are not independent product trials.

| Estimate | Upper coverage at seed 42 / 7 | Mean 95th percentile loss at seed 42 / 7 |
|---|---:|---:|
| Network | 82.28% / 85.13% | 0.00567 / 0.00535 |
| Constant | 95.00% / 95.00% | 0.00587 / 0.00587 |
| Adjusted network | 98.61% / 98.78% | 0.00477 / 0.00487 |

Lower loss is better. The raw network underestimated the distance too often. Adjustment reduced the loss but overshot the intended coverage. All three methods selected the same three edges, leaving the wider unused strip intact. No localization gain can be attributed to the neural forecast over the simpler alternatives. Both the model choice and the comparisons are retrospective.

## Reproduction

Use the directories and ordering in [the travel experiments](TRAVEL_SUPPORT.md#reproduction). The final loop requires the matching paired checkpoints. It refits the original inspector, compares the alternative masks pixel by pixel and validates changed triples against the forecast replay.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m travel_forecast_check "${ordered[@]}" | cmp - travel_forecast_results.txt
python -B -m travel_forecast_audit travel_edges_results.txt travel_forecast_results.txt
python -B -m travel_forecast_validation "${roots[2]}" | cmp - travel_forecast_validation.txt
python -B -m travel_forecast_check --calibrated "${ordered[@]}" | cmp - travel_calibration_results.txt
python -B -m travel_calibration_audit travel_forecast_results.txt travel_calibration_results.txt
python -B -m travel_coverage "${roots[2]}" | cmp - travel_coverage_results.txt
for seed in 42 7; do
  python -B -m forecast_live ".artifacts/five/live-both-$seed" "$seed" 2 "${roots[@]}"
done
```

## Fresh verification on all screw bags

Both [fresh runs](forecast_live_results.txt) completed on all 341 photographs. The [live comparison](forecast_live.py) refit the integrated inspector at seeds 42 and 7. It checked the annotated, overlapping and predicted pixel counts before review for every photo against its paired checkpoint. The changed image keys and all 48 resulting count triples per run matched the reachable-edge replay. Each record contains the product, seed, photograph count and changed triples by key.

| Seed | Original logical Dice | Reviewed logical Dice | Improved | Worsened |
|---|---:|---:|---:|---:|
| 42 | 92.85% | 95.82% | 47 | 1 |
| 7 | 92.79% | 95.75% | 47 | 1 |

Only logical warnings changed. Image 113 regressed both times. On every reviewed image the raw forecast, constant distance, adjusted forecast and nearby-edge rule produced equal masks pixel by pixel after occupied regions were removed. The improvement is reproducible on this benchmark and the simpler control achieved it too. The fresh runs verify this review on screw bags only. The five-product combined figures above remain count replays.
