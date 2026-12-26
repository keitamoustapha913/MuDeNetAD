# Does an unfamiliar component explain a relationship alarm?

The shared detector can flag a whole relationship when a small area is damaged. On juice bottle 027 at seed 42 the relationship alarm covered all 303 annotated pixels but marked 22,836 pixels in total. Can we tell when the smaller warning is more appropriate?

We refit the shared composition detector on normal photographs for both products that selected context prediction. For every landmark with a learned relationship, we compared its patch to normal patches at the corresponding landmark. We removed median color shifts, ranked matches using clipped errors and took the median error of the five closest examples at each pixel. A patch must exceed the strongest smoothed error on normal validation images to raise a warning.

We compared any unusual linked patch with just those whose neural encoders also reported a relationship conflict. We tested keeping the high-error pixels and extending support to half the threshold. Results reuse earlier predictions from the [texture inspector](INVENTORY_TEXTURE.md). The material update affects neither of these products.

| Product and strategy | Logical Dice | Structural Dice | Mean structural Dice per image | Structural misses | Good images flagged |
|---|---:|---:|---:|---:|---:|
| Bottle before | 85.42 / 86.72 | 62.26 / 65.40 | 43.85 / 43.19 | 33 / 34 | 6 / 2 |
| Bottle, narrow existing conflicts | 76.14 / 75.18 | 63.12 / 66.39 | 44.07 / 43.43 | 33 / 34 | 6 / 2 |
| Bottle, fill empty predictions | 85.42 / 86.70 | 62.41 / 65.95 | 48.77 / 51.13 | 25 / 20 | 6 / 4 |
| Connector before | 93.93 / 94.01 | 66.94 / 71.69 | 45.01 / 45.88 | 26 / 29 | 4 / 3 |
| Connector, narrow existing conflicts | 88.53 / 88.00 | 65.16 / 68.78 | 44.30 / 44.89 | 26 / 29 | 4 / 3 |
| Connector, fill empty predictions | 93.90 / 93.97 | 66.42 / 71.26 | 45.01 / 45.88 | 26 / 29 | 8 / 5 |

Values are percentages or counts at seeds 42 / 7. The two comparisons use `narrow_conflict_0.5` and `fallback_any_0.5`. Narrowing warnings dropped bottle logical Dice below target. Filling empty predictions helped on bottles but added connector false alarms and recovered no missed connectors. Neither policy was adopted. The next question is whether spatially aligning normal patches more precisely can reduce false alerts caused by ordinary changes in position.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    for root in "$HOME/Downloads/juice_bottle" .artifacts/five/splicing_connectors; do
        python -m normal_parts.paired_novelty_check "$root" "$seed" "$out"
    done
done
python -m normal_parts.paired_novelty_results "$out" | cmp - <(xz -dc normal_parts_paired_novelty_results.json.xz)
python -m normal_parts.paired_novelty_results
python -m unittest tests.test_paired_novelty
```

## Comparing alignment with a learned damage mask

We tested two ways to reduce confusion between movement and damage. Both use the same automatically discovered landmarks, linked to the surrounding appearance by the shared detector. They receive 24 × 24 patches from normal training photographs. The maximum smoothed score on normal validation images sets the alarm threshold separately for each landmark.

* **Alignment** selects 24 candidate patches by clipped appearance error. It translates each candidate by up to three cells using normalized correlation on the central region. A candidate contributes no error where translation leaves it without coverage. As before, the five closest examples supply the median error.
* **Neural segmentation** trains a small convolutional network for each linked landmark. Inputs contain color and coordinates within the discovered patch. During training we artificially change the color of small regions, paste a fragment from another example or fill a region with a sampled color. The network predicts which pixels visibly changed. Some examples stay clean.

For confirmation we also require both methods to raise a warning on the same image before filling an empty prediction. They can disagree about where damage occurred. We evaluate each proposed outline separately. The comparison uses the same archived preceding stages as above.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for mode in align denoise; do
    out=$(mktemp -d)
    for seed in 42 7; do
        for root in "$HOME/Downloads/juice_bottle" .artifacts/five/splicing_connectors; do
            python -m normal_parts.paired_novelty_check "$root" "$seed" "$out" "--$mode"
        done
    done
    archive=normal_parts_aligned_novelty_results.json.xz
    if [[ $mode == denoise ]]; then archive=normal_parts_landmark_denoise_results.json.xz; fi
    python -m normal_parts.paired_novelty_results "$out" | cmp - <(xz -dc "$archive")
    python -m normal_parts.paired_novelty_results "$archive"
done
python -m normal_parts.novelty_agreement
python -m unittest tests.test_paired_novelty tests.test_aligned_novelty
```

### What changed after alignment?

All rows below use half-threshold outlines on previously empty images. The agreement rows use the aligned outline when both methods fire. Scores are percentages for seeds 42 / 7.

| Product and method | Logical Dice | Structural Dice | Mean structural Dice per image | Structural misses | Good images flagged |
|---|---:|---:|---:|---:|---:|
| Bottle before | 85.42 / 86.72 | 62.26 / 65.40 | 43.85 / 43.19 | 33 / 34 | 6 / 2 |
| Bottle aligned | 85.41 / 86.72 | 63.37 / 65.60 | 52.87 / 48.61 | 18 / 26 | 7 / 2 |
| Bottle neural | 84.68 / 85.78 | 57.18 / 58.88 | 43.98 / 43.67 | 31 / 31 | 10 / 7 |
| Bottle agreement | 85.42 / 86.72 | 62.29 / 65.40 | 44.54 / 43.19 | 32 / 34 | 6 / 2 |
| Connector before | 93.93 / 94.01 | 66.94 / 71.69 | 45.01 / 45.88 | 26 / 29 | 4 / 3 |
| Connector aligned | 93.90 / 93.99 | 66.56 / 71.42 | 45.01 / 45.88 | 26 / 29 | 7 / 6 |
| Connector neural | 93.75 / 94.00 | 64.76 / 71.59 | 45.15 / 45.88 | 25 / 29 | 16 / 4 |
| Connector agreement | 93.93 / 94.01 | 66.94 / 71.69 | 45.01 / 45.88 | 26 / 29 | 4 / 3 |

Alignment by itself recovered more damaged bottles than the original patch comparison at seed 42, but fewer at seed 7. The synthetic training objective produced too many false warnings on normal photographs. Requiring agreement removed every additional false alarm but kept only one recovered bottle across the two runs. These are exploratory comparisons on the development benchmark.

## Requiring a cluster of strong scores

Several extra alarms on good connectors had only one or two high-scoring cells surrounded by much weaker evidence. We tested a rule that requires a square of four adjacent cells above the normal validation maximum. We retain only connected regions that contain such a square. The same rule applies to every linked patch. The size of the square and the half-threshold used for expansion are engineering choices informed by this benchmark.

The selected policy fills only previously empty masks. For bottles, it recovered overlap on 13 previously missed damaged examples at seed 42 and six at seed 7. All changed images had some overlap with the actual defect. There were no changed connector predictions and no changes on good products or logical defects. Some outlines remain too small. On bottle 085 at seed 42, only 1,420 of the 11,611 annotated pixels were covered.

| Bottle metric | Previous 42 / 7 | With cluster check 42 / 7 |
|---|---:|---:|
| Logical Dice | 85.42 / 86.72 | 85.42 / 86.72 |
| Structural Dice | 62.26 / 65.40 | 63.17 / 65.62 |
| Combined Dice | 82.81 / 84.14 | 82.91 / 84.16 |
| Mean structural Dice per damaged image | 43.85 / 43.19 | 53.02 / 47.83 |
| Complete misses out of 94 damaged bottles | 33 / 34 | 20 / 28 |

Use the same commands as the alignment comparison with `--support` and `normal_parts_novelty_support_results.json.xz`. The selected entry is `fallback_any_0.5`. For integrated inference use `ComponentInspector.learn(train, val, seed).predict(image)` from `normal_parts.component_inspector`.

### Checking the five-product comparison

The verifier composes the prior outline results with the selected inventory, material and linked-component decisions. It checks every photograph against counts produced during model inference. The new fits cover bottles, connectors and pushpins. The unchanged moving-inventory and material paths use the earlier [screw-bag](INVENTORY_TEXTURE.md) and [breakfast-box](MATERIAL_NEIGHBORS.md#integrated-verification) fits. Matching annotated, predicted and overlapping pixel counts does not prove pixel-for-pixel identity.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for root in "$HOME/Downloads/juice_bottle" .artifacts/five/{pushpins,splicing_connectors}; do
    mkdir "$out/${root##*/}"
    for seed in 42 7; do
        python -m normal_parts.repeated_inspector_check "$seed" "$root" "$out/${root##*/}" --components
    done
done
python -m normal_parts.component_inspector_results "$out" | cmp - <(xz -dc normal_parts_component_live.json.xz)
python -m normal_parts.component_inspector_results
python -m unittest tests.test_component_inspector
```
