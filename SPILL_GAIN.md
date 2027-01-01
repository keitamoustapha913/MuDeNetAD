# Can the network decide whether a new outline is better?

The [appearance comparison](SPILL_IDENTITY.md) needed explicit rules for growing and shrinking warnings. Here a small network estimates how much Dice would change if we accepted a proposal. Positive predictions trigger replacement. No product name, image identifier, defect class, annotation or absolute pixel threshold enters that prediction.

## Training without defective products

The [simulation](spill_gain.py) draws 24,000 hypothetical comparisons per fit. It assumes concentric masks, so their intersection is the smaller area. This lets us compute a Dice difference for each example without real defect masks. The two-vote proposal is the second largest of four nested outlines. Agreement is the smallest area divided by the largest.

- **Ratio** varies the noise on the old warning and the four proposed outlines. The warning can refer to one object or a collection of objects. The network sees log area ratio and agreement.
- **Reference** also varies local defect sizes and simulates models outlining an ordinary component instead of the defect. It adds log proposal area relative to the geometric mean of the healthy validation area bounds. The two bounds no longer serve as decision thresholds.
- **Coupled** makes the existing warning more accurate and the four proposals more variable when the proposal targets an unrelated object. It reduces proposal variation when targeting the actual defect. This change tests several related assumptions together.

The simulation uses designed distributions. It does not learn how frequently these errors occur in a factory. In real photos the outlines need not be nested.

## Two groups of saved proposals

Each group contains four independent outline fits on the same collection. We replay the [direct evaluation](SURFACE_JOINT.md) with the sizes and agreement from the saved identity records. Only nine breakfast photos per group have a voted proposal. Predictions for all other photographs remain unchanged. The median is taken over four predicted Dice differences before deciding, using seeds 42, 7, 13 and 29.

| Decision | Breakfast structural Dice, group 0 / 1 | All structural Dice, group 0 / 1 |
|---|---:|---:|
| Original warning | 89.51% / 89.51% | 88.70% / 88.70% |
| Ratio | 89.30% / 89.42% | 88.57% / 88.65% |
| Reference | 89.30% / 89.42% | 88.57% / 88.65% |
| Coupled | 89.63% / 89.71% | 88.78% / 88.83% |
| Prior appearance and size rules | 91.20% / 91.18% | 89.73% / 89.72% |

Both initial simulations accepted an excessive expansion on 056. The reference median also damaged a logical warning on 047 in group 0. The coupled median changed only 016 in group 0 and 010 and 016 in group 1. It preserved logical predictions and all 15 pooled passes. Some individual fits still changed 047 or 056. No method in this new comparison recovered the large improvement on 024. The area ratio cannot tell us whether the old warning covers several distinct objects or spills into the background surrounding one object. Measuring that spatial distinction is a useful next test.

The coupled version improved on the unmodified masks in both groups but remains weaker than the engineered review. It stays experimental. This retrospective comparison reuses the same photos and includes choices informed by earlier errors.

## Reproduce

Run from the repository root in the vision environment. The [report](spill_gain.txt) lists the simulation, outline group, seed or median, changed photographs, breakfast metrics, five-product metrics and number of pooled targets passed. Each metric list gives pooled logical, structural and combined Dice followed by mean structural Dice per damaged photo.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m spill_gain_report | cmp - spill_gain.txt
python -B -m unittest tests.test_spill_gain tests.test_spill_identity
```
