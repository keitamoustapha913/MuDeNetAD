# Which screw-bag errors are worth fixing?

## What would perfect corrections buy us?

We used the marked defect areas to calculate hypothetical upper bounds on the two [blocked-opening runs](OPENING_SCAN.md). Each row changes only the named cases and keeps every other prediction. Good photographs count towards structural Dice. These are diagnostic calculations, never available to an inspector.

| Hypothetical correction | Start 42 | Start 7 |
|---|---:|---:|
| Current structural Dice | 72.50% | 75.69% |
| Perfect outlines on damaged photos with no prediction | 77.92% | 78.45% |
| Perfect outlines on all damaged photos with zero overlap | 80.38% | 80.55% |
| Remove all warnings on good photos | 73.45% | 77.36% |
| Perfect outlines only where the warning already overlaps damage | 91.90% | 92.91% |

Even choosing the better of the two complete masks for every photo to maximize pooled Dice reaches only 78.70%. For a trial Dice fraction d, select the mask with the largest twice-correct pixel count minus d times predicted area. Update d to the resulting pooled Dice and repeat until unchanged. The truth area is fixed, so at convergence no choice can raise the score.

These figures explain why recovering missed damage alone cannot pass 85%. We need to improve boundaries on existing warnings as well. Run `python -m normal_parts.outline_budget` to reproduce the bounds.

## Practicing partial damage

Several missed photos had a broken or displaced section of a metal rim. We used recurring openings found in normal photos to estimate centers and sizes. We removed part of the surrounding wall and filled it with the color inside the opening. A second training procedure sometimes shifted a section instead. The synthetic training target emphasizes pixels that visibly changed. The simulated sector shape and size range are engineering choices.

Using the largest training response on good images as the alarm limit and only filling empty predictions gave these results.

| Training | Structural Dice at 42 / 7 | Misses at 42 / 7 | Good photos flagged at 42 / 7 |
|---|---:|---:|---:|
| Existing inspector | 72.50 / 75.69% | 17 / 12 | 5 / 6 |
| Remove a section | 70.95 / 75.58% | 16 / 12 | 6 / 8 |
| Remove or shift a section | 72.09 / 75.46% | 17 / 11 | 9 / 7 |

Removal recovered 032 only at start 42. Mixed training recovered 017 only at start 7. Letting the mixed model replace existing warnings reduced structural Dice to 61.07% and 66.05%. No tested setting improved structural Dice at both starts. We excluded this stage from the main comparison.

Run each fit for SEED 42 and 7 with separate output directories and the screw-bag dataset as ROOT. Combine reports by seed into the rim erase and bend archives. The audit checks both training and validation limits, peak and connected scores, and both policies.

```sh
python -m normal_parts.rim_scan SEED ROOT ERASE
python -m normal_parts.rim_scan SEED ROOT BEND --bend
python -m normal_parts.rim_results
python -m unittest tests.test_rim_scan tests.test_opening_scan
```
