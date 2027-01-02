# Learning which outline to trust

A rough warning caught the damage on breakfast box 035, but it included a lot of surrounding food. A closer inspection found a tighter outline. The [previous rule](SHARED_SURFACE_RETRY.md) rejected that outline because the color detector saw something the neural patch detector missed. In run 42 this left 1,331 healthy pixels inside the warning.

The new network learns when switching outlines is likely to improve Dice. On box 035 it removed 1,172 incorrect pixels and lost just one correct pixel in run 42. The same choice hurt box 041 in run 7. A sharp edge can belong to only part of a damaged object.

## Teaching the choice without real defect labels

1. Start with the loose material regions discovered from healthy images. On each healthy validation photo, draw two simulated foreign objects per region and make a separate edit that shifts material across the whole region. The edited area provides the correct outline for each exercise.
2. Create rough outlines by averaging the edit mask into blocks of 4, 8 and 16 pixels and varying the cutoff. Run the existing fine checks on the edited photo. Keep exercises where both rough and fine predictions are nonempty.
3. Measure agreement between the color and neural checks, the sizes of the two proposed outlines, and how strongly the color changes across each boundary at two distances. Compare the fine boundary against the rough one in the same photo.
4. Train a small neural network with 24 hidden units to predict fine Dice minus rough Dice. For overlapping proposals, switch when the predicted gain is positive. Keep disjoint warnings unchanged. Empty predictions still use the previous recovery procedure. With no training examples the inspector falls back to the fixed rule.

Only breakfast boxes qualified for both fine checks. No product names or preset component coordinates enter the decision. The features, simulation and requirement for some overlap are engineered. Earlier experiments using grid alignment were unstable on irregular outlines. Several feature choices were examined using benchmark errors. This is a retrospective experiment.

## Results on real photos

The [seed 42](shared_outline_choice_42.txt) and [seed 7](shared_outline_choice_7.txt) reports compare the same preceding masks. Each cell gives the two runs in that order.

| Selection method | Mean Dice per damaged box | Pooled structural Dice |
|---|---:|---:|
| Before retry and selection | 67.391 / 63.426% | 88.853 / 88.774% |
| Fixed agreement rule | 69.075 / 66.027% | 89.016 / 88.884% |
| Linear regression | 68.835 / 66.422% | 88.975 / 88.923% |
| Neural regression | **69.488 / 66.593%** | **89.076 / 88.951%** |

These are all changes from the fixed rule. Scores are Dice on each affected photo.

| Box | Run 42, fixed → learned | Run 7, fixed → learned |
|---|---:|---:|
| 011 | 76.67 → 94.39% | 78.35 → 93.95% |
| 035 | 77.07 → 96.55% | 77.71 → 96.55% |
| 039 | Unchanged | 71.71 → 95.12% |
| 041 | Unchanged | 69.10 → 62.18% |

Both runs kept every logical and healthy prediction. Physical hits remained at 81 and 79 of 90. The two runs share the same photos. The improvement comes from a few cases and does not establish generalization.

## Simulated changes on reserved photos

For this check, every fourth source photo was excluded from training the selector. Earlier fine detectors had used healthy validation photos for calibration. Each edit can generate several exercises. The [comparison](shared_outline_choice_challenge.txt) measures mean gain in Dice percentage points over keeping the rough outline.

| Seed | Exercises | Always switch | Linear | Neural, masks only | Neural with edges | Best possible choice between the two |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 220 | −5.818 | 10.006 | 10.635 | 10.687 | 10.819 |
| 7 | 213 | −8.963 | 9.037 | 10.202 | 10.226 | 10.338 |

Adding the two edge measurements helped little on simulated changes. In a separate exploratory replay on real photos, training on the first three measurements alone reduced Dice by 22.3 points on box 041 in run 42 and 22.5 points on box 029 in run 7 relative to the fixed rule. Both stayed unchanged with edge measurements. The mask-only model also improved box 040 by 2.2 points in run 7, which the full model missed. These examples motivated the feature choice and need independent confirmation.

The final selector used all simulated exercises. Real evaluation used freshly refitted fine detectors and saved inputs from the composition warning review. A separate replay from saved simulation features and candidate masks reproduced all 550 final masks and all box scores. The other four products retain their previous scores.

## Reproduction

The report columns give seed, product, comparison, pooled logical Dice, logical hits, pooled physical Dice, physical hits, pooled combined Dice and healthy alarms. Recomputed rows also give mean physical Dice, physical warnings with no correct pixels and mean logical Dice. To regenerate the preceding predictions as well, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_outline_choice_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_outline_choice_${seed}.txt" -
done
grep -hE '^[0-9]+ [0-9]+ -?[0-9]+\.' "$tmp/"{42,7}.log \
  | diff -u shared_outline_choice_challenge.txt -
```
