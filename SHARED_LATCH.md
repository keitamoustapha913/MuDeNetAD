# Which way does a repeated component face?

The [extra component study](SHARED_UNPAIRED.md) left nine complete misses among damage photos 073 to 084. In each, a normally bright strip appeared on the opposite side of one row. The lever could still be present but raised. Counting colored components alone could confuse this change with a different number of rows.

## Training on intact components

We use the [foreground network](SHARED_CASING.md) to align each member of a pair so it faces its partner. A wire sometimes joins a housing in the foreground mask. A second alignment uses morphological opening to remove thin connections. We keep plausible widths in either view.

Inside each aligned patch we measure color strength as the range of its three channels. Correlation between rows at different separations gave a repeat interval of 31 pixels on healthy training photos. We estimate the far edge from the last column that is strongly colored in a majority of central samples. The interval and edge were identical in both runs.

A small neural network sees normal row profiles and horizontally reversed copies, including small random shifts. It learns to distinguish the two directions. At inference we select the strongest reversal and require a score above both the healthy validation maximum and a logit of log(99). This score alone does not establish a calibrated probability. We estimate the row center from the network and refine it using the observed colored region. The outline spans the observed leading edge to the learned far edge and covers one repeat interval.

The unguarded comparison allows reversal predictions even when an extra component exists. This damages the correct outline on 050, increasing its errors from 694 to 4,885 pixels. We therefore preserve the preceding detector when at least three candidate components exist. The simpler control measures color strength directly on opposite sides and uses the same extra-component check.

## Results and limitations

Both the direct comparison and the network located all 12 affected levers. The earlier predictions had overlapped three of these defects. On 073 the earlier mask contained thousands of pixels but missed the annotated area completely. Both runs recovered nine previously missed damage photos and preserved healthy and logical predictions. These experiments show the value of alignment and local orientation. They do not establish that the neural classifier is necessary.

The orientation task, crop sizes, candidate dimensions, correlation search and projection rules remain engineered. The evaluation is retrospective and covers one product with this particular repeated structure.

Each pair lists seeds 42 and 7. The direct comparison slightly outperformed the network on pooled structural Dice in the first run. The order reversed in the second.

| Method | Structural Dice | Mean Dice per damaged photo | Damage overlap out of 85 | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 59.850 / 72.560% | 28.840 / 28.241% | 35 / 33 | 85.437 / 86.502% |
| Direct comparison | 67.280 / 81.539% | 40.958 / 40.290% | 44 / 42 | 85.927 / 86.995% |
| Unguarded network | 66.244 / 80.528% | 40.453 / 39.894% | 44 / 42 | 85.871 / 86.944% |
| Guarded network | 67.256 / 81.596% | 40.938 / 40.379% | 44 / 42 | 85.926 / 86.999% |

The first run still marked 74,600 pixels across seven healthy photos. The second marked none. The two runs correctly localized 201,395 / 201,257 of 259,765 damaged pixels, but their predicted areas on damaged photos differed by 30,994 pixels. This makes the earlier broad warnings a priority for calibration.

## Reproduction

The report fits the earlier inspector again for connectors and checks its pooled metrics and counts against the archive. The other four products reuse the earlier rows after declining the pair check. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_latch_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_latch_42.txt) · [Seed 7 report](shared_latch_7.txt)
