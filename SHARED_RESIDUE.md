# Finding extra material beside normal parts

Photo 068 was the largest single error after the [missing head study](SHARED_HEADLESS.md). The detector missed all 4,985 annotated pixels. Two connected metal pieces touched an ordinary screw. Fitting a rectangle to the connected outline merged material from both objects.

## Learning the parts of a screw

The new detector uses the earlier length estimates to find examples where both long parts are easy to isolate. In each seed, 71 of the first 96 healthy training photos contained a pair that matched both templates with a score of at least 0.53. The wider end and the remaining length supply approximate training labels for the head and shaft. The split uses the learned width. No human drew these labels.

A convolutional network predicts the head, shaft or surrounding area for each four-by-four pixel cell. Its inputs describe local brightness, contrast and fine texture. Training randomly flips both the image and the labels. During inspection the model checks 96 directions around likely heads. It assigns the two lengths to different heads using the network predictions, brightness and texture. Weak fits are skipped.

The inspector masks the fitted pair and the compact parts detected by the earlier network. It skips cases where that network already reports a confident extra compact part. In the remaining interior it groups nearby textured pixels and selects the group with the most excess texture. It only acts on previously empty predictions.

## How to distinguish a loose object from a poorly fitted screw

On some healthy photos the fit left part of a shaft exposed. We estimate the typical repeating frequency from the automatically labeled shaft cells on healthy training photos. Each matching pixel discounts the candidate score in proportion to the fraction of the group with that texture. The warning limit is the larger of the healthy maximum across training and validation and three times the squared reference width. The final outline fills the convex hull of the selected pixels. This can bridge gaps and include background.

## Results

Each pair lists seeds 42 and 7. A single correct pixel qualifies as a hit. Each control uses the same fitted pair. The energy control omits the frequency discount and calibrates its own threshold. The texture control retains the discount and marks only the textured pixels.

| Method | Logical Dice | Structural Dice | Mean per damaged photo | Damage hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|---:|
| Previous | 92.079 / 91.153% | 71.517 / 71.025% | 49.641 / 48.661% | 53 / 53 | 1 / 1 |
| Energy with filled outline | 92.181 / 91.305% | 75.364 / 74.447% | 53.750 / 52.770% | 57 / 57 | 2 / 3 |
| Discount with textured pixels only | 92.253 / 91.379% | 75.354 / 74.964% | 54.383 / 53.448% | 58 / 58 | 1 / 1 |
| Discount with filled outline | 92.195 / 91.337% | 76.479 / 76.036% | 54.737 / 53.771% | 58 / 58 | 1 / 1 |

Combined Dice rose to 91.923 / 91.070%. Both runs recovered photos 059, 060, 065, 066 and 068. On photo 068 the first run covered 4,942 of 4,985 annotated pixels and included 1,125 pixels outside the annotation. Both runs still missed 24 damaged bags. Logical coverage increased from 87 / 88 to 100 / 100 of 137. Some new outlines barely touch the correct region, so coverage alone overstates the improvement.

Filling the outline improved structural Dice by 1.125 and 1.072 percentage points over marking only textured pixels. It reduced logical Dice by 0.058 and 0.042 points. We retained the filled version for its larger gain on physical damage. These comparisons do not isolate the effect of the neural model because every new variant shares it.

The head and shaft labels depend on engineered geometry. The pose search assumes two lengths and a wider end. The frequency check, coverage margins, outline rule and thresholds are also engineered. Test failures informed these decisions. The study measures retrospective performance. It cannot establish generalization to an unseen product.

## Reproduction

The [report](normal_parts/shared_residue_report.py) checks for recurring moving components on all five collections. Only screw bags qualify. It refits the previous inspector, checks its pooled metrics and counts against the earlier archive and evaluates all 341 bag photos. The other four products retain their archived scores. Column four of active rows counts training photos with accepted pairs.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_residue_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_residue_42.txt) · [Seed 7 report](shared_residue_7.txt)
