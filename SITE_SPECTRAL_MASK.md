# From learned relationships to an outline

The [context reconstruction model](SITE_SPECTRAL_CONTEXT.md) highlighted related regions, yet its masks rarely covered the correct area. We separated three possible reasons for the gap.

* **Alarm.** Did any cell exceed the threshold learned from healthy validation images?
* **Ranking.** If the threshold were chosen separately for every defective image with access to the annotation, how much overlap could these scores ever achieve?
* **Resolution.** How good could a mask be if it could select any subset of whole grid cells?

The last two diagnostics use annotations only for evaluation. We sort cells by score for the ranking limit and by annotated fraction for the resolution limit, computing the best Dice over distinct thresholds. Identical values stay together. The calculation uses the exact cell areas produced by nearest-neighbor resizing, including unequal cell sizes.

## Diagnosing the raw scores

Seed 42, original 16 by 16 grid. Dice columns average over logical defect images.

| Collection | Empty masks | Actual mean Dice | Best per-image threshold | Best possible grid mask |
|---|---:|---:|---:|---:|
| Bottle | 71/142 | 17.49% | 70.52% | 83.89% |
| Box | 46/83 | 21.85% | 52.20% | 88.51% |
| Bag | 128/137 | 0.23% | 33.54% | 73.05% |
| Pins | 77/91 | 2.15% | 32.19% | 64.73% |
| Connector | 84/108 | 2.01% | 46.61% | 79.25% |

Bottles have substantial room for improvement from changing the threshold alone. The ordering of suspect cells is a bottleneck on bags and pins. Even an ideal choice of whole cells limits accuracy on those products.

## Learning a spatial decoder

We trained a small network on reconstruction errors from healthy photos. Each training grid contributes one unchanged example and seven edited examples. Inside randomly placed rectangles the errors increase by a factor sampled uniformly in log space between one and eight. The network predicts which cells were changed. It sees only the log-transformed errors. Its two spatial layers give it a five by five field of view. A control sees only the current cell.

In each held-out rotation, four collections provide the neural training examples. For the source error grids we use the statistical reconstruction rule to avoid using the target collection to fit either network. The target supplies its own healthy reference bank, the learned context model's input statistics and calibration photos. We measure the output on its real logical defects and healthy test photos.

The original threshold was the 95th percentile of each healthy validation photo's maximum score. It served two jobs, deciding whether to raise an alarm and deciding which cells to include. We keep it for alarms. For outlines we apply the same synthetic rectangle exercise to healthy validation grids. Among edits that trigger an alarm, choose the cutoff with the best mean synthetic Dice from a grid of 101 score quantiles and the alarm threshold. We require the cutoff to be at most the alarm threshold. If no edit triggers, both thresholds remain equal. An unflagged photograph always keeps an empty mask.

## What improved?

Each pair shows seeds 42 / 7. Mean Dice gives all 561 logical test photos equal weight. Each product's pooled Dice includes its healthy false positives. The fourth column averages those five pooled scores with equal product weight.

| Method | Mean Dice, one threshold | Mean Dice, separate thresholds | Average pooled Dice, separate thresholds | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|
| Raw reconstruction | 8.45 / 8.51% | 13.98 / 14.27% | 24.26 / 24.45% | 28 / 28 |
| Three by three average | 15.72 / 15.74% | 19.13 / 19.17% | 28.07 / 28.08% | 46 / 46 |
| Five by five average | 17.60 / 17.60% | 17.90 / 17.92% | 28.88 / 28.81% | 42 / 42 |
| Single-cell network | 8.48 / 8.53% | 14.13 / 14.27% | 24.41 / 24.45% | 28 / 28 |
| Spatial network | 16.76 / 17.76% | 20.63 / 20.63% | 27.76 / 27.92% | 31 / 32 |

The spatial network had the highest mean per-photo overlap. The five by five average gave a higher average pooled score and more healthy alarms. Changing the outline cutoff left every method's alarm count unchanged. The spatial network found at least one correct pixel on 199 / 207 logical photos after the change, up from 195 / 202.

## One set of weights for all five products

We also trained one context network and one decoder per seed using all five healthy training collections. Within each collection, every fifth training photograph supplied queries and the rest supplied reference patterns. The networks then stayed frozen. Each product supplied its own healthy statistics and validation thresholds. This measures a shared fit across familiar collections. It does not test transfer to an unseen collection.

| Product | Held-out pooled logical Dice | Joint pooled logical Dice | Joint mean logical Dice | Joint healthy alarms |
|---|---:|---:|---:|---:|
| Bottle | 59.75 / 59.10% | 58.98 / 58.75% | 47.84 / 48.86% | 1 / 0 |
| Box | 47.36 / 47.42% | 47.85 / 48.34% | 32.09 / 32.49% | 6 / 8 |
| Bag | 0.31 / 0.43% | 0.35 / 0.37% | 0.22 / 0.25% | 4 / 3 |
| Pins | 1.58 / 2.03% | 2.62 / 6.34% | 5.20 / 6.09% | 18 / 18 |
| Connector | 29.79 / 30.61% | 31.63 / 32.21% | 14.59 / 14.33% | 14 / 10 |

The joint model left 341 of 561 defective photos empty in each run. Its mean logical Dice was 20.56 / 20.98%. No collection met the 80% pooled logical goal with this standalone model. The successful experimental detector still uses additional component and inventory reasoning.

## Doubling the resolution

We kept the held-out networks trained on 16 by 16 grids, recomputed the target statistics on 32 by 32 grids and recalibrated both cutoffs. The theoretical mean Dice ceiling rose to 91.36% for bottles, 94.06% for boxes, 83.88% for bags, 77.96% for pins and 87.78% for connectors. Actual pooled logical Dice reached 57.15 / 57.22%, 51.13 / 51.35%, 0.26 / 0.61%, 1.48 / 0.71% and 23.93 / 23.94%, respectively. The same filters now see a smaller fraction of the photograph. This comparison tests direct transfer across resolutions.

## Reproduction

Use roots in the order bottle, box, bag, pins and connectors. Each printed row reports pooled Dice, mean Dice, best per-photo threshold Dice, empty predictions, overlapping predictions and healthy alarms. These are retrospective experiments.

```bash
python -m normal_parts.site_spectral_mask_check "${roots[@]}"
python -m normal_parts.site_spectral_mask_check "${roots[@]}" --joint-only
python -m normal_parts.site_spectral_mask_check "${roots[@]}" --side 32
python -m unittest tests.test_site_spectral_mask tests.test_site_spectral_context tests.test_site_agreement tests.test_site_attention
```

For inference, pass arrays of healthy grids from `grid_context.describe` to `SharedMask.learn(groups, seed)`. Call `shared.adapt(train, val)` with the target's healthy grids. The returned detector's `predict(image)` takes one BGR image and returns a boolean mask at the image dimensions. It needs no annotation or product name.
