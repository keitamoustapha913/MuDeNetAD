# A link can change position without changing color

The last missed logical example had two red ends that overlapped in the image. Every column contained red. The earlier color check could therefore see a continuous link even where its center jumped several pixels.

## Learning the location of a jump

We use the existing discovery of two supports and the span between them. Across the five healthy training collections only the connectors passed this discovery check. We follow the center of the visible material column by column and normalize distances by its learned width. We skip windows with inconsistent amounts of visible material.

A small neural network sees changes in position within each window. Training uses 8,192 samples from healthy paths, half with synthetic displacements. The target is the signed displacement weighted by proximity to the center of the window. An earlier version trained only with nearly centered jumps sometimes placed a warning four pixels away on a straight synthetic path. Varying the location teaches the model where to place its peak.

We flag a peak only when it exceeds the maximum on healthy training and validation paths. The outline is an ellipse scaled by width and estimated displacement. The path extraction, window selection and outline rules are engineered. Earlier nonempty predictions are protected.

## What changed on connector 007

| Method | Predicted pixels | Correct pixels of 90 | Dice |
|---|---:|---:|---:|
| Previous | 0 | 0 | 0% |
| Largest adjacent position change | 82 | 67 | 77.91% |
| Initial neural estimate | 93 | 73 | 79.78% |
| Center-weighted estimate | 93 | 77 | 84.15% |

Both seeds gave the same counts. The simple comparison also found this case. One improved outline is insufficient evidence of a general neural advantage.

Only this photo changed. Mean logical Dice per defective connector increased from 84.42% and 84.35% to 85.20% and 85.13%. All 561 logical images across five products now have some overlap. Healthy alarms remain 12 and 8 of 575. Structural misses remain 47 and 49 of 432.

We refit the path model on normal data and replayed the empty connector predictions, carrying forward cached earlier counts. We inspected the missed example during development. These results still need independent evaluation.

## Reproduction

Compare omission_move, step_difference and step_learned in the five-product evaluation.

```sh
python -m unittest tests.test_site_step
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --step
```
