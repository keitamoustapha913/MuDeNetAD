# Where is the missing material?

In four breakfast boxes the food left a gap around the edges of a compartment. The [previous pipeline](SITE_FADE.md) raised an alarm in each photo, but the outlines scored below 44% Dice. In photo 050 it marked 114,132 pixels for a shortage covering 33,091 pixels. The inspector needed to distinguish a smaller pile from an entirely missing ingredient.

## Learning the shape of a shortage

The inspector finds recurring colored regions in healthy photographs using the existing [compartment discovery method](normal_parts/materials.py). Only breakfast boxes had at least two such regions among the five products. For each region we measure where material appears, close small gaps and resize its coverage map to 48 by 48 cells. The model learns the average map for each region.

We make four kinds of training examples from healthy maps. We shrink the contents toward the middle, cut away one side, remove a circular patch or leave the map alone. The network learns to distinguish the first case from the other three. Its input is the difference from typical coverage averaged into a 12 by 12 grid. Both compartments share the same network. Training uses no real defect masks or product coordinates.

A decision must exceed zero, every score on healthy training and validation maps for that region, and scores on simulated alternatives from validation maps. Including those alternatives prevents a mixed-up compartment from looking like a smaller pile. We only revise an existing warning. The network decides when the shape fits. A second saturation threshold learned inside each region identifies the exposed area to highlight. The synthetic changes, grid size, 13-pixel closing operation and choice of outline remain engineered.

## What changed on individual photos?

| Box | Prior Dice, seeds 42 / 7 | New Dice, both | Marked pixels | Overlap | Predicted pixels |
|---|---:|---:|---:|---:|---:|
| 048 | 37.96% / 35.92% | 85.64% | 24,526 | 22,237 | 27,403 |
| 049 | 42.97% / 42.31% | 87.92% | 27,410 | 25,609 | 30,844 |
| 050 | 40.66% / 40.66% | 88.65% | 33,091 | 30,851 | 36,510 |
| 051 | 43.19% / 43.38% | 87.66% | 29,304 | 26,983 | 32,261 |

No other prediction changed. All four new outlines still include some extra pixels.

## Does measuring the total amount work as well?

Each alternative uses the same outline method. Scores below are pooled logical Dice on breakfast boxes.

| Decision method | Seed 42 | Seed 7 |
|---|---:|---:|
| Keep earlier predictions | 86.99% | 87.00% |
| Amount below the healthy minimum | 82.74% | 82.79% |
| All four quarters below their respective minima | 84.72% | 84.74% |
| Network calibrated only on healthy maps | 84.44% | 84.46% |
| Network also calibrated on simulated alternatives | 88.80% | 88.82% |

Healthy-only calibration mistakenly changed the outlines on logical photos 001 and 002 in both runs. The additional calibration prevented those errors. Mean logical Dice per affected box across all 83 logical photos rose from 82.44% / 83.00% to 84.67% / 85.26%.

The benchmark informed the choice of simulation and calibration. This demonstrates an improvement on one product. It does not establish transfer to an unseen product.

## Reproduction

The first command learns from healthy photos and checks all four sets of proposal counts. The second replays the interventions on earlier archived predictions and verifies the annotation areas across all five collections. A full rerun from images and a blind evaluation remain open.

```sh
python -m normal_parts.site_shrink_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_shrink_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
