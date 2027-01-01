# Which end of a part is missing?

A broken screw can leave a perfectly ordinary-looking shaft. The pixels that should contain its head now look like background. The [previous inspector](SHARED_ARCS.md) missed all the damage in photos 024, 030 and 037. Their annotations cover 4,283 pixels in total.

## Learning from intact parts

The inspector starts with two recurring lengths learned from healthy bags. It finds intact pairs and keeps template matches scoring at least 0.55. For each match it crops a strip from one end, then does the same at the opposite end. The amount removed equals the learned reference width. These equally short examples force the classifier to use appearance to distinguish the two ends.

Each strip is sampled both ways with nine small alignment shifts. Only the view starting where the wider end was cut receives a positive label. Narrow, short proposals from healthy training images provide additional negatives when present. A small neural network compares brightness, contrast and changes along the shaft in four sections. Training uses the first 96 healthy images.

At inspection time the model looks at narrow pieces about one reference width shorter than either normal length. It scores both orientations. At least one logit must be positive, and the difference must exceed both the largest qualifying difference on healthy validation images and log(4). The latter requires a fourfold difference in predicted odds. A rectangle extends from the selected end in the direction of the missing material. Existing warnings stay unchanged.

## Results

Each pair shows seeds 42 and 7. A hit means at least one defective pixel was highlighted.

| Method | Structural Dice | Mean per damaged photo | Damage hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous | 69.477 / 68.970% | 46.314 / 45.333% | 50 / 50 | 1 / 1 |
| Wider end alone | 68.857 / 68.377% | 49.641 / 48.661% | 53 / 53 | 6 / 6 |
| Positive neural score | 68.870 / 68.391% | 49.641 / 48.661% | 53 / 53 | 6 / 6 |
| Positive score with direction check | 71.517 / 71.025% | 49.641 / 48.661% | 53 / 53 | 1 / 1 |

Logical Dice stayed at 92.079 / 91.153%. Combined Dice rose to 91.742 / 90.821%. The final check kept the three recoveries and removed five additional alarms from the positive score alone on healthy bags in each run.

The wider end alone gave the correct direction on all three recovered photos. The strongest evidence for the network here is its ability to discard misleading candidates. The experiment provides little evidence about choosing the correct end when shape is misleading.

The width ratios, alignment checks, confidence floor and rectangular outline remain engineered. The fixed floor was chosen after examining benchmark errors, including healthy false alarms. No test photo supplied a training pair. These retrospective results need independent validation.

## Reproduction

The [report](normal_parts/shared_headless_report.py) checks for recurring moving components on all five products. Only screw bags qualify. It refits the previous inspector, checks its pooled metrics and counts against the previous archive, then compares predictions on all 341 bag photos. The other four products retain their archived scores. Column four of active rows counts training examples including augmentations.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_headless_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_headless_42.txt) · [Seed 7 report](shared_headless_7.txt)
