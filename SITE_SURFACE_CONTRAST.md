# Finding a reflection and a pale object between moving parts

The earlier [reflection detector](SITE_GLINT.md) needed a long bright ridge. In breakfast box 006 the visible reflection is short and curved. In box 019 a pale object looks similar to the tray, with a shadow along one side. A check for unusual color alone often selected a normal patch of yellow fruit elsewhere in the photo.

## What the networks learn

We reuse the region, typical component radius and brightness cutoff learned by the earlier detector. Only breakfast boxes supplied this region in the five-product replay. The code receives no product names or supplied compartment coordinates.

We measured patches on the exposed surface in 351 healthy training photos and 62 healthy validation photos. The learned radius of 64 pixels gave patch widths of 9, 17 and 33 pixels. More than 92% of a patch must be bright enough to qualify. We sample every fourth pixel and measure its distance from the nearest boundary.

One neural network estimates the 99th percentile of ordinary brightness variation from position, patch width, average brightness, color differences and distance from the boundary. The second predicts color differences and their uncertainty given the location, width, brightness and contrast. Each network is trained twice. For each patch we keep the smaller of the two responses for each check.

- **Interior reflection.** Farther than a quarter radius from a boundary, measure contrast above the predicted upper limit. When this exceeds the maximum on healthy photos, mark exposed pixels where darker components appeared in more than half of training photos. This occupancy map can cover disconnected gaps. A local circle of one radius around the warning reached only 41.26% Dice on box 006.
- **Compact object.** Farther than an eighth of a radius from a boundary, multiply excess contrast by the positive shortfall in the two standardized color differences summed together. When this exceeds its own healthy maximum, initialize a graph cut around the strongest patch. The graph cut uses color and neighboring pixels to estimate the outline.

Both checks leave an existing warning untouched. The region selection, fractions of the learned radius, patch measurements, score combination and outline rules are engineered. We explored different scales and scores after inspecting test failures. An interior warning can highlight unrelated gaps if only one small area is affected.

## What changed in the replay?

The new stage checked all 102 healthy boxes and the eligible defective photos. We applied it to 113 and 118 previously empty predictions in the two incoming runs. Earlier nonempty pixel counts and the other four collections were carried forward. The earlier [color prediction stage](SITE_COLOR_PREDICTION.md) preserved the same incoming counts as its predecessor.

| Box | Ground truth pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 006 | 14,560 | 12,254 | 10,777 | 80.38% |
| 019 | 1,466 | 1,167 | 1,167 | 88.64% |

Both incoming runs used the same pair of network starts, 42 and 7, for this new stage. Each pair below describes the two incoming replays. The new stage added no healthy warnings and changed no logical predictions.

| Measure | Before | After |
|---|---:|---:|
| Structural Dice on boxes | 86.93 / 86.66% | 87.34 / 87.08% |
| Mean structural Dice per damaged box | 55.77 / 53.95% | 57.65 / 55.83% |
| Complete misses among 90 damaged boxes | 18 / 22 | 16 / 20 |
| Complete misses among all 432 damaged products | 33 / 35 | 31 / 33 |

With a different pair of network starts, 13 and 31, box 006 retained the same outline. The compact warning on 019 scored 21.70 against a healthy limit of 23.09 and was missed. This second pair added no healthy warnings. These experiments show sensitivity to initialization and limited evidence of transfer. No other product activated the new stage.

## Reproduction

Run the five collections in the order shown. Compare the records named `color_prediction`, `surface_interior`, `surface_local` and `surface_combined`. For the alternate fit pass `seeds=(13, 31)` to `Surface.learn` in the harness, leaving earlier fits unchanged.

```bash
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --surface-contrast
python -m unittest tests.test_site_surface_contrast
```
