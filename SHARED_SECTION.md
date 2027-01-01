# Which section changed?

The [strip review](SHARED_LINE.md) found small marks along a connection. Two of its three largest remaining errors involved the size of the damaged area. On photo 023 the inspector found only 759 of 8,628 defective pixels. On photo 074 it highlighted 7,157 pixels for a defect covering 2,255. These errors went in opposite directions, so simply expanding all the outlines would make one of them worse.

## Learning the sections

The [new review](normal_parts/shared_section.py) uses the supports detected by the span model. It groups healthy supports by height, splitting the sorted measurements where a gap exceeds the typical connection thickness. It rotates and mirrors the crops into the same orientation. The existing [pattern estimator](normal_parts/endpoint_surface.py) finds dips in the average color profile. This gave groups with two, three and five sections without supplying their positions or counts.

A small convolutional network sees healthy sections alongside mirrored or partially desaturated copies. It learns to distinguish the altered examples. A section must score above both zero and the highest healthy validation logit. We compare this with a simpler check for color strength below 70% of the lowest healthy validation value.

* If some sections change, mark their learned boundaries. Preserve an existing small warning if the proposed area is more than twice as large. This avoids expanding small defects on 016 and 018. Empty predictions can still acquire a warning.
* If all sections change, mark the whole support. If none changes but continuity between sections falls below 70% of the healthy validation minimum, mark a split support.
* If detection truncates a support by more than the typical connection thickness, restore its usual width from its outside edge. For whole supports, reduce the rectangle's width and height by half and one connection thickness to limit background.

These decisions are engineered. When different kinds of evidence coexist the implementation prioritizes whole changes, then partial changes, then splits.

## Results on 312 connector photos

Each pair gives seeds 42 and 7. Single changes below are applied separately to the previous predictions.

| Review | Pooled structural Dice | Mean per damaged photo |
|---|---:|---:|
| Previous | 79.36 / 78.44% | 54.18 / 50.15% |
| Only whole changes | 81.49 / 80.57% | 54.85 / 50.82% |
| Only partial changes | 82.33 / 82.08% | 57.79 / 55.84% |
| Only splits | 81.11 / 80.24% | 55.13 / 51.10% |
| Neural classifier without protecting small warnings | 85.78 / 85.91% | 58.34 / 57.07% |
| Color comparison with protection | 86.30 / 86.10% | 59.41 / 57.47% |
| **Neural classifier with protection** | **86.30 / 86.10%** | **59.41 / 57.47%** |

The selected model found 8,509 correct pixels on 023 and 1,956 on 074, with predicted areas of 9,102 and 2,075. On 062 the tighter outline lost 348 correctly identified pixels. On 017 the large error remains. The second run recovered 073, 075 and 082 from empty warnings. Complete damage misses fell from 21 / 26 to 21 / 23 out of 85. Logical and healthy counts were unchanged, including one healthy alarm in the first run.

The neural and color methods produced identical final counts per photo. The comparison supports using the learned sections. It does not show that the classifier outperforms the simpler method. We inspected benchmark errors when designing the rules. Independent evaluation is still needed.

Across five products the [updated report](FIVE_PRODUCT_PROGRESS.md) passes 13 of 15 pooled targets. Only the connector route changed. The other four use the previous archived counts.

## Reproduction

Run from the repository root with the vision environment active. Set ROOT to the extracted connector directory. The check fits on good photos and scores every proposed mask after inference. Fresh live fits matched all 312 predicted and overlapping pixel counts at both seeds. The live command refits the entire inspector and checks the predicted and overlapping pixel counts on every photo against the archived results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
for seed in 42 7
do
  python -B -m normal_parts.shared_section_check "$ROOT" "$seed" | gzip -9n | base64 | cmp - "shared_section_$seed.txt"
  python -B -m normal_parts.shared_section_live "$ROOT" "$seed"
done
python -B -m normal_parts.shared_section_report
python -B -m unittest tests.test_shared_section
```
