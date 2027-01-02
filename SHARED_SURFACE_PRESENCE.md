# Detecting an ingredient that is absent

The [previous inspector](SHARED_SURFACE_ORIGIN.md) missed the same four logical breakfast boxes in both runs. Three boxes had banana chips with no visible almonds. The fourth had exposed tray around an underfilled mixture. Recognizing foreign material cannot by itself explain why an otherwise familiar ingredient is missing.

## Two lessons from healthy photos

**Which appearances should be present together?** In each automatically discovered region of loose material, we average hue over small neighborhoods. Imagine looking at a patch of a nut instead of one dark spot on a banana chip. Averaging reduces the influence of tiny shadows and speckles. We use sine and cosine so that similar colors on either side of the hue scale stay close.

A small neural network assigns each neighborhood to four possible groups. Training rewards confident assignments and a diverse mixture of groups within each healthy image. The network receives neither ingredient names nor a list of expected quantities. Four is the chosen number of outputs. A group can correspond to a color shared by several ingredients.

We measure each group's average share and keep its minimum over healthy training and validation images. When a share falls below half that minimum, with 0.001 added to both shares before comparison, we highlight the affected region. The [earlier standalone study](SHARED_COMPLETION.md#finding-a-missing-ingredient-in-a-full-region) used individual colors. The comparison here holds the learned regions and the training objective fixed while changing the neighborhood from one to five grid cells across.

**Where should the tray be covered?** The discovered regions give reliable examples of food in their interiors. Food can extend beyond these boundaries. Labeling every exterior pixel as background made the network underestimate healthy coverage. We now leave a six-cell band around these regions unlabeled and use more distant positions as negative examples. The classifier learns from hue and local Lab color measurements.

Within the expanded region, we expect coverage wherever the classifier found food in more than half of healthy examples. If the covered fraction drops below the lowest healthy fraction, highlight the uncovered positions. We also compare a simpler saturation threshold.

Both checks run only on blank predictions. The shared eligibility rule requires at least two interior regions with high local variation relative to their fixed appearance and overall changes. Only breakfast boxes qualified. The networks train on the first 96 healthy photos, with 62 additional healthy photos for calibration. We used the same 160 by 128 grid as the existing region detector.

## Results on 275 breakfast boxes

Pairs show seeds 42 and 7. A hit means at least one correct pixel. Mean logical Dice gives each logical photo equal weight.

| Check | Logical hits of 83 | Logical Dice | Mean logical Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 79 / 79 | 87.805 / 86.336% | 79.704 / 77.681% | 87.837 / 86.602% |
| Individual hues | 79 / 79 | 87.805 / 86.336% | 79.704 / 77.681% | 87.837 / 86.602% |
| Neighborhood hues | 82 / 82 | 88.680 / 87.166% | 82.557 / 80.464% | 88.507 / 87.236% |
| Saturation coverage | 80 / 80 | 87.962 / 86.494% | 80.578 / 78.555% | 87.957 / 86.693% |
| Learned coverage | 80 / 80 | 87.941 / 86.483% | 80.516 / 78.516% | 87.942 / 86.714% |
| **Neighborhood hues and learned coverage** | **83 / 83** | **88.813 / 87.310%** | **83.369 / 81.299%** | **88.610 / 87.347%** |

The selected checks left every healthy and physical prediction unchanged. Healthy alarms stayed at 1 / 3 of 102. Structural Dice stayed at 87.883 / 87.268%. Saturation gave slightly better logical outlines on the underfilled tray, but in the second run it also lowered structural Dice to 87.140% despite one additional physical hit.

| Newly reached photo | Annotated pixels | Predicted pixels | Correct pixels |
|---|---:|---:|---:|
| 006 | 40,299 | 34,464 / 36,768 | 30,126 / 30,302 |
| 012 | 40,094 | 34,464 / 36,768 | 29,231 / 29,407 |
| 013 | 37,250 | 34,464 / 36,768 | 27,888 / 28,064 |
| 048 | 24,526 | 17,584 / 17,104 | 14,190 / 14,425 |

The first three outlines use the same learned compartment in each run. They indicate where an ingredient is missing. They cannot infer the exact positions of absent pieces. On photo 048, coverage fell to 83.48 / 83.85%, below healthy minima of 84.97 / 91.39%. In a trial labeling the entire exterior as background the healthy minima were only 61.30 / 64.09%, and both runs missed the defect.

We inspected test failures and tried different color representations, neighborhood sizes and numbers of groups. Results are retrospective. The two seeds share the same photos. One underfilled tray provides limited evidence about coverage. Four groups, the shortage threshold, the boundary width and the eligibility rules were designed by hand. Independent evaluation is still needed.

## Reproduction

Run from the repository root in the existing vision environment.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_surface_presence_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

The command regenerates the prior inspector for eligible products. During development we reused previous masks reconstructed from stored responses, checked their aggregate scores and retrained the new checks. A separate replay on saved regions recounted the affected pixels. The other four products carry forward their archived scores after checking eligibility on healthy images.

The [seed 42](shared_surface_presence_42.txt) and [seed 7](shared_surface_presence_7.txt) reports list logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Recomputed rows append mean structural Dice, the number of misplaced physical warnings, and mean logical Dice.
