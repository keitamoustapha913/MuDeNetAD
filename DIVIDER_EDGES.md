# Learning both edges of a missing divider

The [motion experiment](DIVIDER_MOTION.md) drew each strip at 40% of its predicted peak brightness. A broad, dim prediction can cross that threshold over too many pixels. The edge experiment learns where the material starts and stops in healthy images.

## Learning and calibration

For each discovered interface, the [edge model](divider_edges.py) estimates a brightness split by Otsu segmentation on 372 normal training trays. In each section it keeps the connected interval around the strongest response. This prevents a second, disconnected reflection from moving the outside edge. These measurements are estimates of visible boundaries, not manual labels.

The inputs for each visible section are the intensity-weighted center and the midpoint of the connected interval. A regularized linear model and a masked neural network learn to predict both endpoints of a hidden interface. Each missing interface is excluded from both inputs. Training uses no supplied tray coordinates. The original grid detector still discovers the lattice and flags gaps.

We hid each interface on 35 healthy validation trays. Minimizing squared endpoint error gave the network 48.87% weight at seed 42 and 44.38% at seed 7. A second fit minimizes absolute width error between two estimates, the typical training width for this section and the width predicted from its neighbors. Both seeds selected the typical width. Depending on the section, the median width was four to nine pixels. The position still depends on the visible tray.

## Healthy reconstruction

The remaining 34 healthy trays supplied 748 single-divider holdouts. The table shows mean absolute errors in pixels against the estimated healthy edges. The row with exchanged predictions uses the preceding photograph's estimate. The original grid alarm was calibrated using all 69 healthy validation images. These images do not constitute an independent test of gap detection.

| Estimate | Edge error 42 | Edge error 7 | Width error 42 | Width error 7 |
|---|---:|---:|---:|---:|
| Fixed endpoints | 1.905 | 1.905 | 0.547 | 0.547 |
| Linear | 0.537 | 0.537 | 0.623 | 0.623 |
| Neural | 0.561 | 0.565 | 0.606 | 0.592 |
| Joint endpoint prediction | 0.510 | 0.509 | 0.583 | 0.583 |
| Separately calibrated width | **0.505** | **0.506** | **0.461** | **0.461** |
| Exchanged predictions | 2.888 | 2.867 | 0.461 | 0.461 |

The exchanged predictions retain identical width error because the fitted width is constant for each section. The large change in position error shows that the model uses information from other dividers in the same photograph.

## Isolated localization on 13 defective trays

| Estimate | Mean Dice 42 | Mean Dice 7 | Pooled Dice 42 | Pooled Dice 7 |
|---|---:|---:|---:|---:|
| Original grid | 68.91% | 68.91% | 68.18% | 68.18% |
| Previous motion review | 83.67% | 83.43% | 83.82% | 83.85% |
| Linear endpoints | **85.31%** | **85.31%** | **85.45%** | **85.45%** |
| Neural endpoints | 83.80% | 83.03% | 84.18% | 83.72% |
| Separately calibrated width | 84.94% | 84.58% | 85.23% | 85.15% |

The calibrated version improved over the motion review on ten photographs at seed 42 and eleven at seed 7. The regressions were 063, 066 and 069 at seed 42 and 069 and 076 at seed 7. Both runs scored below the original grid on 063 and 067. The simpler linear model had the highest Dice on this set even though the calibrated model did best on held healthy endpoint error. This experiment provides no evidence that the neural predictor alone is superior.

These are logical defects. The pooled scores in this table describe only the 13 divider photographs. The [screen](divider_edges_check.py) uses baseline areas and refits the grid prediction for each eligible case. It compares the grid pixels exactly to the proposed coarse strip before moving it. The original counts matched the archived baseline. Only pushpins qualified among the five products. A later scene prediction with equal area could differ in location. The optional full evaluator checks the final mask directly. Full verification of this option remains pending.

## Reproduction

Use the collection paths from [the inventory setup](LIVE_INVENTORY.md).

```bash
python -B -m divider_edges_check "${roots[@]}"
for seed in 42 7
do
    python -B -m composition_review --edges "$seed" "${roots[@]}"
done
```

The [recorded screen](divider_edges_results.txt) lists neural and width weights, mean absolute endpoint and width errors in healthy table order, and pixel triples in localization table order. Each triple contains actual, correctly highlighted and predicted pixel counts.
