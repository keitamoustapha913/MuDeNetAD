# Which shaft appearances belong together?

The [independent endpoint detector](SHARED_SHORTFALL.md) recovered unusually short parts. Several remaining logical misses had two ordinary parts of the same length. When a washer touched a tip, the strongest change in brightness could lie beyond the actual end. Even a small angle error could move the measurement off a long shaft.

## Learning the pair

The [pair inspector](normal_parts/shared_pairing.py) reuses the neural head map. It samples 31 nearby directions around each proposed shaft. Brightness contrast on both sides and repeating texture help choose the alignment. We search separately for continuing texture in the region between the two familiar lengths. The most frequent texture band along healthy shafts supplies the reference. We exclude overlapping tracks that might describe the same item twice.

For each eligible healthy pair, we measure texture strength, brightness and contrast in the extension and compare them with the main shaft. A [small neural classifier](normal_parts/shared_roles.py) sees unordered pairs. Its training objective rewards distinct item assignments while penalizing changes in their counts across healthy photos. It receives no labels for long or short parts.

A pair can trigger a warning when both items receive the same assignment. We require the weaker of the two classification margins to exceed every healthy conflict and log(999), equivalent to a two-class softmax output above 0.999. This threshold is an engineered choice, not a calibrated probability of a defect. Both possible extensions are highlighted because either part might be the incorrect replacement. Previous warnings are preserved.

## Controls

**Texture** splits the two items by a threshold halfway between the median lower and higher texture strengths in training pairs. **Loose** uses the learned classifier with the healthy conflict limit alone. **Complete** also requires the confidence margin. All use the same pose estimates and outline rule.

Pairs show seeds 42 and 7. A hit means at least one correctly highlighted pixel.

| Method | Logical Dice | Mean Dice per logical photo | Hits out of 137 | Healthy alarms out of 122 | Structural Dice |
|---|---:|---:|---:|---:|---:|
| Prior | 92.322 / 91.441% | 67.668 / 66.476% | 119 / 115 | 1 / 1 | 85.139 / 85.218% |
| Texture | 92.427 / 91.507% | 73.385 / 70.724% | 128 / 122 | 3 / 3 | 83.502 / 82.881% |
| Loose | 92.444 / 91.540% | 73.385 / 70.724% | 128 / 122 | 2 / 1 | 84.253 / 85.063% |
| Complete | 92.460 / 91.540% | 73.385 / 70.724% | 128 / 122 | 1 / 1 | 85.139 / 85.218% |

Both classifiers assigned one item to each group in every eligible healthy validation pair. This covered 49 and 43 of 60 photos. The remaining photos failed the pair quality checks. On the development benchmark the simple texture check recovered the same logical photos but added two healthy alarms per seed. The stricter neural version kept the previous structural and healthy predictions. It gave up some partial overlap on physically damaged photos where the alternative methods highlighted too much area.

The checks still assume two distinct tracks, a recurring texture and two length groups. The angular search, frequency range, outline geometry and decision thresholds are engineered. Test failures influenced development. The result does not establish generalization to unseen products.

## Reproduction

The [report](normal_parts/shared_pairing_report.py) checks for recurring moving parts in all five healthy collections. Only screw bags qualify. It refits the earlier inspector, checks its pooled metrics and counts against the [previous report](SHARED_SHORTFALL.md) and evaluates all 341 bag photos. Other products retain their archived scores. Column four of active rows counts training pairs.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_pairing_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_pairing_42.txt) · [Seed 7 report](shared_pairing_7.txt)
