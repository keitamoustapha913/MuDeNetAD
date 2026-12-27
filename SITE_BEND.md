# Finding bent and shortened points

In the experimental pipeline, a pushpin could have the right color and sit in the right place while its thin metal point was bent. The previous detector missed all marked damage in 32 or 33 of 81 damaged trays. That made thin points worth examining separately.

The existing selection step chose stationary repeated objects only for pushpins. We estimate the length of the narrow extension from the normal shape, align both ends of each object and look at each end in a 48 by 48 pixel window. We simulate bending the point in a normal photograph or removing its end. This supplies examples of damage and an approximate outline without using real damage labels for training.

A small neural network learns to answer two questions. Does this view contain damage? Which pixels are affected? We replace the previous mask with the strongest view's outline only when its score exceeds every score on normal validation trays. Each training run uses its own network and calibration. The outline uses a probability cutoff of 0.5.

## Results on pushpins

Each pair lists seeds 42 and 7. A miss means the outline touched none of the marked defect.

| Training | Pooled structural Dice | Mean per damaged tray | Misses out of 81 | False alarms out of 138 |
|---|---:|---:|---:|---:|
| [Previous detector](SITE_TINT.md) | 46.70% / 43.96% | 44.10% / 41.28% | 32 / 33 | 2 / 2 |
| Simulated bends | 56.80% / 53.42% | 58.52% / 55.98% | 15 / 15 | 5 / 4 |
| Simulated bends and shortened ends | 57.81% / 53.38% | 59.16% / 55.47% | 13 / 16 | 2 / 2 |

Adding shortened ends removed the extra false alarms and preserved all logical detections. It cost one physical detection compared with bends alone in the second run. Across all five products the final experiment missed 198 of 432 damaged images in each run. All five logical and combined targets passed, and all five structural scores remain below 85%.

Only the strongest view is used, so damage at multiple sites could be missed. The choice of simulated damage was informed by test failures. This is a retrospective experiment separate from the [main detector](FIVE_PRODUCT_PROGRESS.md).

## Reproduction

Run these commands from the repository root with the five data directories in the shell array named roots.

```bash
python -m normal_parts.site_bend_check "${roots[@]}" --bend-only
python -m normal_parts.site_bend_check "${roots[@]}"
python -m normal_parts.site_bend_results
python -m unittest tests.test_site_bend
```

The first two commands regenerate the compressed counts. The third replays the second archive, including alternative mask cutoffs and a control requiring both models to agree. The reported settings are False and index 2. To replay the bends control, use read("site_bend_only") in place of read("site_bend") in the report.
