# Distinguishing missing connections from unfamiliar colors

After the [mixture experiment](SITE_ASSORT.md), connectors scored under 78% combined Dice. The largest single logical error in the first run was a short assembly with a whole-frame annotation. Only 34,085 of 204,800 pixels were highlighted. In other examples the [gap check](SITE_GAP.md) interpreted small foreground fragments near the ends as evidence of a partially intact connection. It also kept existing warnings even when they covered little of the missing span.

## What changed

Fit the same support discovery and neural color classifier on each normal training collection. Only connectors qualified. Require two usable supports on at least 80% of validation photos. Record the smallest separation, lowest fraction of occupied columns and median foreground thickness from normal validation photos.

* Below half the smallest separation, mark the whole scene. This assumes a global error and follows the annotation convention for severely shortened assemblies. It provides no precise physical outline.
* Below half the lowest normal coverage, propose the region between the two supports by interpolating their boundaries. Checking only the middle half of the span confused some partial breaks with absent connections.
* Before accepting the missing-region proposal, check whether a continuous shape remains visible in grayscale. White and dark green wires sometimes escaped the color model. Use intensities above twice the patch's 40th percentile and a morphological opening over 15% of the separation. If a connected run spans at least 75% of the distance, trace its median position in each column and use the normal thickness around that line.

These checks can replace an existing warning. The neural model learns color from approximate training masks. The shape check, thresholds and choice of outline are engineered. A bright background or a curved connection could invalidate the trace. We used benchmark errors to design these checks, so this is a retrospective evaluation.

## Connector results

Pairs are starts 42 and 7. Each control starts from the same previous masks.

| Check | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous | 80.29 / 80.13 | 38.36 / 39.34 | 77.22 / 77.13 |
| Separation only | 82.66 / 82.45 | 38.36 / 39.34 | 79.46 / 79.33 |
| Middle coverage only | 84.13 / 83.90 | 36.82 / 37.59 | 80.61 / 80.42 |
| Full coverage only | 84.68 / 84.45 | 36.82 / 37.59 | 81.10 / 80.90 |
| Separation and full coverage | 86.92 / 86.64 | 36.82 / 37.59 | 83.23 / 82.98 |
| Also verify the shape | 86.92 / 86.64 | 44.67 / 45.11 | 84.49 / 84.22 |

Mean combined Dice per defective connector increased from 38.67 / 39.01 to 45.67 / 45.94. Logical misses stayed at 12 / 11 of 108, structural misses at 42 / 40 of 85 and false alarms at 5 / 4 of 119. Better outlines account for the improvement.

Across all five products the experimental pipeline reached 84.97 / 84.86 logical, 56.71 / 57.48 structural and 82.36 / 82.35 combined pooled Dice. Breakfast boxes remain below 80% combined. All five still fall short of 85% structural. The stronger standalone detector is unchanged.

## Reproduction

Run `python -m normal_parts.site_span_check` with the five product directories and then `python -m normal_parts.site_span_results`. Separate live refits using `normal_parts.site_span.inspect` with blank incoming masks matched all 312 connector decisions per start, including area and intersection for all 30 replacements. The replay retains previous counts where the new check abstains.
