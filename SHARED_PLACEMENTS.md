# Finding a part when it moves or disappears

The [variant detector](SHARED_VARIANTS.md) recognized a familiar icon on the wrong liquid. When a label was missing, that comparison often had nothing to match. An average template also confused the lower text label with a smooth area of liquid.

## How healthy images supply training examples

We start with the healthy appearance groups learned by the previous study. We find areas inside the product that stay bright across every group. Only juice bottles qualified among the five collections. The first 96 healthy images yielded two regions, measuring 28 by 27 and 26 by 10 cells on an 80 by 160 grid. Neither label coordinates nor names were supplied.

A convolutional network sees color and the difference between each pixel's brightness and its neighborhood average. For each region it learns to give at least one nearby location a high score and to reduce the four strongest scores far away. The exact location can change across healthy images. After training, the strongest response gives a location for each region. We record the minimum, median and maximum coordinates over training and healthy validation photos.

A negative peak suggests absence. A peak beyond the observed range suggests movement. The detector marks the expected area, adding the observed area when a part moves. A bright object outside the product can also attract the network, so we discard moves outside the learned outline. For a single alarm, we require unusually poor template agreement or, for a missing part, unusually low local texture. Multiple simultaneous alarms can pass together. The control called raw skips these additional appearance checks.

## Refining broad warnings

A broad warning about the surrounding material often covered healthy labels. If no placement alarm survives and the earlier warning exceeds 80% of the learned varying area, we fill the outer product contour and remove the two labels at their best nearby template positions. This replaces the earlier mask and can discard a real defect elsewhere. Finally, when the network finds all parts in place, we allow the translated template to confirm a local versus surrounding conflict independently of the earlier icon classifier.

These choices include engineered search distances, margins, brightness thresholds and rules for combining alarms. The previous healthy appearance grouping and the new detector use the same training photos. Test failures influenced the design. This remains a retrospective development experiment.

## Which errors improved?

The following diagnostic uses only the listed logical photos. Each cell compares pooled Dice before and after the change. Healthy false alarms are counted in the full report below.

| Cases | Logical photo numbers | Seed 42 | Seed 7 |
|---|---|---:|---:|
| Missing labels | 000–023 and 072–083 | 55.34 → 84.89% | 69.16 → 81.27% |
| Displaced labels | 051–059 | 42.84 → 77.81% | 52.03 → 76.44% |
| Exchanged labels | 060–071 | 44.16 → 91.63% | 43.06 → 88.81% |
| Empty product | 024–035 | 76.26 → 93.10% | 76.76 → 93.10% |

Both runs touched the annotations on all 36 missing-label cases, all 12 exchanged-label cases and seven of nine displaced-label cases. A single overlapping pixel counts as a hit. It does not imply a precise outline.

## Full bottle results

Each pair gives seeds 42 and 7. Healthy alarms stayed at six of 94 in both runs.

| Cumulative step | Logical Dice | Logical overlap out of 142 | Combined Dice |
|---|---:|---:|---:|
| Previous | 68.026 / 69.665% | 89 / 92 | 66.359 / 67.441% |
| Raw locations | 78.122 / 76.071% | 114 / 112 | 75.711 / 73.416% |
| Appearance checks | 79.536 / 77.653% | 106 / 104 | 76.831 / 74.772% |
| Surrounding outline | 84.999 / 82.313% | 106 / 104 | 81.480 / 78.745% |
| Complete | 84.999 / 84.336% | 106 / 107 | 81.480 / 80.608% |

The complete model touched fewer logical defects than raw locations. It avoided several large warnings on small icon defects. Mean logical Dice per defective photo reached 63.589 / 63.596%. Structural Dice remained at 52.317 / 50.088% with overlap on 31 / 32 of 94 photos. The earlier product-specific hybrid remains a separate experiment.

## Reproduction

The report refits the earlier bottle inspector and checks its pooled metrics and counts. The other four collections reuse their previous results after declining the new check. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_placements_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_placements_42.txt) · [Seed 7 report](shared_placements_7.txt)
