# Learning unexpected material around a support

The [earlier support check](SITE_TAB.md) found three cases where normally colorful material appeared dull. Three damaged connector photos still had no overlap with the marked region. In 017 and 019 clear material extended beyond its usual boundary. On 044 a normally pale area contained strong color. A search restricted to color loss inside the component missed all three.

## What changed

We use the same healthy support discovery and alignment as before. We expand the view by 32 pixels on every side, projecting it from the original photo so the network can inspect what surrounds the support. We order the learned size groups by height so that a different internal cluster numbering does not change sampling.

Every third pixel supplies five measurements. We record mean brightness, variation in brightness, color strength and the darkest and brightest values in a local neighborhood. For each learned support size the healthy examples give an expected value and variation at each position. The network sees these two maps and how much the current observation differs from them.

We generate 3,000 training patches per run. In about three quarters of them, a soft ellipse blends measurements from another location on a healthy support of the same size. A pixel inside the ellipse is labeled positive when color strength or local minimum brightness rises more than ten units above the healthy mean. This simulates added material or an obstruction hiding dark background holes. The model learns from the resulting changes. The feature choice, artificial labels, crop margins and outline thresholds are hand-designed.

Each detector uses its largest neighborhood response on healthy training and validation photos as the alarm limit. For the neural detector we average the raw network output over a three by three neighborhood. Once a peak exceeds the limit, we follow connected pixels with a score above −1. A stricter control stops at zero. A statistical control separately checks increases in color and minimum brightness relative to normal variation.

## Which method worked best?

Only the connector collection qualified. The stage fills empty predictions, preserving all earlier warnings. The statistical and neural approaches recovered the same two photos. The table shows Dice on each, followed by mean Dice across all 85 physically damaged connectors. Pairs give seeds 42 and 7.

| Method | Photo 017 | Photo 044 | Mean structural Dice |
|---|---:|---:|---:|
| Previous | 0 / 0% | 0 / 0% | 68.78 / 67.17% |
| Statistical | 46.83 / 46.83% | 71.45 / 71.45% | 70.17 / 68.56% |
| Strict neural outline | 51.01 / 49.84% | 81.00 / 75.49% | 70.33 / 68.64% |
| Expanded neural outline | 58.17 / 54.73% | 83.49 / 73.90% | 70.45 / 68.68% |

The expanded outline improved the mean in both runs. On 044 the strict outline was better in the second run. Photo 019 remained a complete miss. On 017 the expanded mask overlapped only 1,166 and 995 of 2,228 marked pixels. Standalone proposals can be wrong, including zero overlap on 018 in both runs. Keeping earlier warnings matters.

Across the [five products](FIVE_PRODUCT_PROGRESS.md), physical misses fell from 24 and 21 to 22 and 19. Healthy alarms stayed at nine in each run. Mean combined Dice per defective photo rose from 79.83% and 79.96% to 79.97% and 80.09%. The improvement depends on just two real examples, and benchmark errors guided the design. These numbers do not establish blind generalization.

## Reproduction

The first command refits the new stage on all five collections and compares the per-photo counts with the archive. The second checks annotation areas and replays the review over archived upstream predictions.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.site_glass_check "${roots[@]}"
python -m normal_parts.site_glass_results "${roots[@]}"
python -m unittest tests.test_site_glass
```

For inference call `Material.learn(train, val, seed)` in [site_glass.py](normal_parts/site_glass.py). Where discovery succeeds, call `refine(image, prior)` after the color loss check.
