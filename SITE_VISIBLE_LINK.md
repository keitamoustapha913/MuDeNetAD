# A pale wire can look like a missing wire

The [previous standalone check](SITE_FINE_SUPPORT.md) missed the marked area entirely on 56 and 55 physically damaged connector photos. Two mistakes mattered. The color check could overlook a white wire, and damage to an end support could look like a missing part.

When the training images support a model of two ends joined by a link, reuse the neural support check trained on healthy examples with simulated damage. Compare the rows of each support with normal coverage and thickness. Highlight the whole support or the affected rows according to the existing selection rule.

When an existing warning suggests a missing link, look for a bright path between the ends. Smooth the darkest color channel at the learned wire width. Require the median column peak to exceed the largest peak on healthy validation images. Interpolate through weak columns and highlight the path at the learned width. A bright background could fool this check.

## Connector replay

Each pair gives seeds 42 and 7. Pooled Dice includes healthy alarms.

| Check | Structural Dice (%) | Mean per damaged photo (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous | 42.83 / 42.27 | 18.61 / 18.31 | 90.31 / 90.20 |
| Whole support | 48.14 / 47.69 | 26.23 / 25.93 | 89.82 / 89.71 |
| Select affected rows | 59.43 / 58.71 | 32.77 / 32.85 | 91.43 / 91.29 |
| Also trace pale links | 69.14 / 68.11 | 35.26 / 35.34 | 92.32 / 92.18 |

Complete physical misses fell to 42 and 41. The outline on structural example 062 got worse. Logical Dice stayed at 93.12% and nine healthy photos still triggered alarms in each run.

We refitted the bridge and support models for both seeds and reproduced all three masks on every one of the 312 connector photos per seed. With archived results for the other four products, pooled logical, structural and combined Dice reached 89.90%, 76.00% and 88.67% for seed 42 and 89.57%, 74.82% and 88.26% for seed 7. These are retrospective replay results. The routing and tracing rules are hand-designed. A fresh five-product evaluation and blind validation remain separate checks.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --visible-link
python -m unittest tests.test_site_visible_link
```
