# Which colors normally appear next to each other?

After the [surface mark experiment](SITE_SCAR.md), the detector still missed 19 and 16 of 85 physically damaged connectors. Some defects changed a small patch of a wire or housing while leaving the connection intact. A color can be familiar by itself and still be unusual next to another color.

## One procedure across all five products

We fitted the same procedure separately on each collection. It receives healthy images without product names, component coordinates or a route selected for a particular product. It only acts on empty earlier predictions.

1. At half resolution, quantize each color channel to eight levels. Count pairs two pixels apart horizontally and vertically on every fourth healthy training photo. Treat both orders equally. Weight a pair by the inverse square root of one plus its count.
2. Sum the horizontal and vertical weights and smooth with windows of 3, 7, 13 and 23 pixels. Calibrate each maximum on healthy validation images. Require all three smaller scales to exceed their limits for a compact warning.
3. Train a convolutional network on 768 crops. One third stay healthy. The rest contain artificial changes in color or brightness. The network sees horizontal and vertical pair rarity and the rarity of the same color repeating. It learns to outline the changed pixels. Multiply its probability by the seven-pixel score. Keep the connected patch at the peak above a quarter of that peak.
4. Also test broad warnings exceeding the three larger limits. Use the 13-pixel map to outline them. On a healthy pushpin tray this incorrectly marked 1,277 pixels. We therefore compared local color averages and root mean squares to nearby training examples. For each sampled point find the closest healthy appearance in a nine-by-nine grid around the peak. Accept a broad warning only when the mean distance exceeds twice the maximum on validation photos at that location.

At the healthy pin the distance was 5.96 against a validation maximum of 3.60. On the foreign object it was 16.40 against 3.50. The local comparison assumes similar framing. The window sizes, synthetic changes, combination rules and factor of two are engineered. Test errors informed these decisions.

## Replay results

Each pair lists seeds 42 and 7. Pooled scores include healthy alarms.

| Method | Connector structural Dice (%) | Mean per damaged connector (%) | Connector misses | Pushpin structural Dice (%) |
|---|---:|---:|---:|---:|
| Previous | 86.82 / 86.16 | 59.76 / 61.29 | 19 / 16 | 85.33 / 85.22 |
| Compact and broad, no local comparison or neural outline | 87.26 / 86.63 | 62.26 / 63.29 | 16 / 14 | 83.67 / 83.57 |
| Compact only | 86.94 / 86.31 | 61.30 / 62.33 | 17 / 15 | 85.33 / 85.22 |
| Compact with neural outline | 87.01 / 86.32 | 61.86 / 62.37 | 17 / 15 | 85.33 / 85.22 |
| Also accept locally unfamiliar broad warnings | **87.34 / 86.64** | **62.81 / 63.33** | **16 / 14** | **85.33 / 85.22** |

The neural outline improved Dice on connector 003 from 42.95% to 83.23% in seed 42. Seed 7 already had a prediction there. On 033 it improved the compact outline from 88.72% to 95.38% and 92.15%. The broad check recovered 047 at 81.03% in both runs. These are the only final changes. Healthy and logical predictions stayed unchanged across all five products. Only connectors improved, so these results cannot establish generalization to other products.

## Verification

We refitted the color tables, validation limits and neural networks for all five products at both seeds. The tables, limits and weights matched the exploratory fits. We evaluated all 619 and 625 previously empty predictions, preserving cached counts for nonempty masks. All 15 pooled targets still passed in both replays. The fresh run through the direction check predates this stage.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --neighbor
python -m unittest tests.test_site_neighbor
```

Compare `scar_supported`, `neighbor_broad`, `neighbor_compact`, `neighbor_neural` and `neighbor_local`.
