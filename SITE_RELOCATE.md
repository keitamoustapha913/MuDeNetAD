# Does moving the product separately from the background help?

A missing assembly can leave the entire fixture intact. The [first scene classifier](SITE_SCENE.md) learned from shifted images and repeated tiles. Both edits can change the background too. This test asks whether the classifier learns a better distinction if the surrounding texture stays in place.

## Matched training comparison

For each of 96 good photos per product, we cluster patches by how different they look from the photo's median color and texture. The higher-distance cluster is a rough foreground estimate. To simulate an empty fixture, we copy the nearest background patch into each foreground location. To simulate a displaced product, we paste the foreground back with a random shift, wrapping at the grid edges. This approximation can misidentify foreground or split an object at an edge.

We compare three sets of synthetic whole-frame changes. The original control uses whole-image edits, the second uses foreground edits and the third mixes both equally. All three use the same intact and locally edited negative examples, the same network, 400 training steps and the same validation rule. Only nonempty predictions can expand to cover the full frame. Resizing cannot recover an image on which the selector produced no warning.

All five collections contribute to the shared classifier. The transfer control leaves each evaluated collection out of classifier training in turn. Its normal examples still supply the reference statistics and validation threshold. The original detector also uses that product. We examined benchmark failures to design this experiment.

## Results across 1,568 photos

Pairs are selector starts 42 and 7. Single classifiers use the matching start. Both ensemble rows average the raw scores from all three training schemes at both starts before computing the validation threshold. Thus both selector runs share one ensemble. These are retrospective comparisons.

| Training | Correct full-frame expansions out of 14 | Other expansions | Connector logical Dice (%) | All five logical Dice (%) |
|---|---:|---:|---:|---:|
| Original | 7 / 9 | 0 / 0 | 55.12 / 61.59 | 69.36 / 70.36 |
| Foreground | 14 / 11 | 1 / 3 | 75.49 / 65.84 | 72.93 / 70.65 |
| Mixed | 14 / 13 | 1 / 3 | 75.49 / 72.73 | 72.93 / 71.55 |
| Ensemble | 13 / 13 | 0 / 0 | 74.16 / 74.08 | 72.65 / 72.60 |
| Transfer original | 5 / 0 | 0 / 0 | 48.86 / 31.27 | 68.43 / 66.11 |
| Transfer foreground | 11 / 10 | 0 / 3 | 67.59 / 63.03 | 71.43 / 70.04 |
| Transfer mixed | 10 / 11 | 5 / 1 | 64.47 / 67.72 | 70.21 / 71.10 |
| Transfer ensemble | 10 / 10 | 0 / 0 | 64.47 / 64.64 | 70.88 / 70.88 |

We prefer the six-model comparison for follow-up because it avoids expanding local warnings in both settings. Averaging only foreground and mixed models corrected all 14 cases but expanded one other warning. The six-model ensemble still leaves 144 / 146 complete logical misses, with mean logical Dice of 51.38% / 51.10%. Pooled structural Dice remains 24.50% / 26.94% and combined Dice reaches 68.94% / 69.15%. Further gains require work on local defects. The main inspector is unchanged.

Run `python -m normal_parts.site_relocate_check` with all five dataset directories, then `python -m normal_parts.site_relocate_results`. The latter checks original classifier scores against the previous archive before reporting results. The live ensemble accepts the six trained classifiers and works with `site_scene.inspect`. The reported comparison replays saved selector outputs.
