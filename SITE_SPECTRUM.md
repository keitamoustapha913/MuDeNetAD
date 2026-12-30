# Was a part really missing?

An [earlier inventory check](SITE_REGISTERED_IDENTITY.md) could mark most of a bag when a screw was short, obscured or close to another object. A typical warning spanned about 150,000 pixels. Some affected defects occupied fewer than 5,000. The error came from deciding how much of the scene was unexplained.

## A second source of evidence

The [patch classifier](normal_parts/site_spectrum.py) learns to recognize surface texture. On a screw, for example, the threads form repeated light and dark bands. For each 32-pixel square sampled every eight pixels, the network receives brightness, contrast and the maximum and mean Fourier amplitudes across 14 frequency bands. Grouping by distance from zero frequency lets the detector use similar evidence across different orientations. No thread spacing enters the code.

Training uses every fourth clear pair found by the existing discovery procedure, 56 of 223 clear training bags. The class for each patch comes from its center in the inferred pair mask. We calibrate on normal validation images. The comparison model receives just the two brightness and contrast features and learns its own thresholds.

Only masks larger than half the learned inventory support enter review. We measure the two largest connected areas above 90% predicted confidence. If the largest is below half the smallest healthy maximum, or the second exceeds half its healthy median, we reconsider a missing elongated part. We switch to the proposed ends and include the starting point of a weak template match below the fifth training percentile. Compact inventory warnings cannot trigger this switch. For remaining broad masks we compare removing visible texture and then also removing detected compact objects.

## Screw bag results

Each pair shows seeds 42 and 7. Pooled Dice includes healthy alarms. The replay used existing pair alignments and was checked against a fresh run for the main policies.

| Policy | Logical (%) | Structural (%) | Combined (%) |
|---|---:|---:|---:|
| Previous | 90.089 / 84.736 | 7.806 / 8.472 | 86.672 / 81.629 |
| Brightness and contrast with both exclusions | 88.032 / 85.728 | 7.932 / 8.612 | 84.516 / 82.267 |
| Spectral review of missing parts | 91.804 / 87.907 | 9.567 / 10.315 | 89.086 / 85.333 |
| Also exclude visible texture | 93.242 / 89.265 | 9.653 / 10.427 | 90.447 / 86.615 |
| Also exclude compact objects | **93.742 / 89.839** | **9.735 / 10.520** | **90.919 / 87.153** |

The switch replaced three and five oversized masks. Mean combined Dice per defective bag rose from 44.966 / 40.405% to 45.774 / 41.657%. Overlap remained at 143 / 132 of 219 defective bags and healthy alarms at 6 / 5 of 122. The main gain was reducing unnecessary highlights. The detector still missed 56 / 59 of 82 damaged bags. The brightness control is weaker, but the experiment cannot isolate which frequencies mattered. Test failures informed the review thresholds and the choice of outlines.

Run the comparison from the repository root with the five dataset directories as arguments.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --spectrum ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
