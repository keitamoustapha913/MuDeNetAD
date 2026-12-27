# Can one network recognize texture loss on different products?

The [previous surface check](FINISH_TEXTURE.md) trained a separate network for each product. A smooth orange surface can be suspicious among pieces of fruit and ordinary on plastic. A shared network that sees only the color and detail of one patch has no way to distinguish those settings.

We kept the same training task and five inputs. We tested three ways of describing the patch.

- **Raw** uses three color channels and two measures of texture.
- **Centered** subtracts the typical detail at that color from each texture measure. The network still receives color.
- **Variation** replaces color with the usual spread of both texture measures and their correlation. The last two inputs are the same centered measurements. Now the network can tell whether a deviation is large for the material.

The reference table groups normal samples into a 32 × 32 × 32 color grid. Gaussian smoothing incorporates neighboring colors. One observation of the global moments provides a fallback for sparse cells. This step uses no product name or expected coordinates.

## What was held out?

Every fourth good training photo supplies the reference table. We trained one shared network on all five products for each seed. We also trained five networks per seed, each omitting one product from the neural training set. In that test, the omitted product still supplies its own healthy reference table and alarm calibration. This measures transfer with normal examples available. It does not establish blind generalization.

## Simulated loss of detail

On a regular sample of validation patches we reduced both detail measures to 55% of their original values. Training used random strengths between 30% and 85%. Patch AUROC measures how often the modified patch scores higher than a randomly chosen normal patch, with ties worth half credit. This synthetic test measures a specific skill. Real localization is evaluated separately below.

Values are percentages averaged over seeds 42 and 7. The final row weights each product equally. The Gaussian control estimates the likelihood of texture loss from the same normal covariance with a fixed shift at the midpoint of the training range.

| Product | Raw shared | Centered shared | Variation shared | Centered held out | Variation held out | Gaussian |
|---|---:|---:|---:|---:|---:|---:|
| Breakfast box | 85.90 | 87.40 | 90.54 | 85.13 | 89.61 | 88.17 |
| Juice bottle | 85.19 | 86.79 | 90.18 | 80.35 | 88.12 | 88.46 |
| Pushpins | 87.86 | 87.01 | 94.74 | 83.82 | 92.75 | 88.46 |
| Screw bag | 77.25 | 76.17 | 86.33 | 66.68 | 84.88 | 80.14 |
| Splicing connectors | 98.47 | 98.90 | 99.82 | 98.70 | 99.72 | 99.89 |
| Mean | 86.93 | 87.25 | 92.32 | 82.94 | 91.01 | 89.02 |

Both seeds improved on every product when switching from centered detail to variation in the held-out test. The Gaussian control scored slightly higher than the held-out network on bottles and connectors. Retraining reproduced all original neural and fixed scores exactly.

## Real photos

We tested the same alarm rule as the earlier surface check. A 13 × 13 average must exceed the maxima on both good validation photos and the other three quarters of the training set. The connected proposal must cover 169 cells before expansion. We score each method on all 1,568 photos, then replay it only where the detector immediately before the earlier surface check predicted nothing. This isolates what each replacement would contribute.

Raw shared weights added no detections to that baseline. Centered inputs added four and two false alarms. When the target product was excluded from training, centered inputs added two false alarms per run. None of those variants recovered an additional defect.

The following scores measure the texture check alone on the complete structural benchmark. Each pair shows seeds 42 and 7. A hit means at least one overlapping pixel. Good-photo alarms are included in pooled Dice.

| Inputs | Pooled structural Dice | Hits out of 432 | Alarms out of 575 |
|---|---:|---:|---:|
| Raw shared | 9.56% / 9.55% | 12 / 14 | 0 / 0 |
| Centered shared | 7.24% / 6.86% | 8 / 8 | 4 / 2 |
| Variation shared | 13.03% / 13.58% | 14 / 14 | 1 / 0 |
| Centered held out | 11.68% / 7.38% | 13 / 6 | 2 / 2 |
| Variation held out | 12.65% / 12.30% | 13 / 13 | 2 / 0 |

Variation improved standalone pooled Dice over centered inputs in both training settings and both seeds. The fixed control reached 10.22% with 17 hits and no healthy alarms. It found more damaged photos than any neural variant.

None of the new checks recovered any previously empty prediction on a defective photo. In run A the shared variation model marked 78,318 pixels on a healthy breakfast box. The held-out model flagged two healthy boxes and the resulting system dropped to 84.20% pooled structural Dice across products. Run B added no alarms. The existing per-product check remains in the main inspector. The gain on simulated texture loss does not establish that the remaining defects involve this kind of change.

## Reproduction

Set the Bash array `roots` to the five dataset directories. Each contains train, validation and test splits. Run from the repository root.

```bash
for mode in '' '--spread'; do
    python -m normal_parts.finish_context_probe $mode "${roots[@]}"
    python -m normal_parts.finish_context_check $mode "${roots[@]}"
    python -m normal_parts.finish_context_results $mode
done
```

The two probe archives contain a fixed score followed by pairs for raw, conditioned and held-out neural models, ordered by seed. The variation probe also includes the Gaussian control. The real-photo archives store calibration maxima, annotation area and seven pairs of overlap and predicted area per photo.
