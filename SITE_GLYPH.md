# Can an inspector learn to spot missing print?

Six damaged bottles had missing characters. The previous detector left all six photos blank. A missing stroke can look just like clean paper. The clue is that a stroke usually appears at that particular spot.

## Learning from healthy photographs

The same procedure searches each collection for a patch with strong, recurring dark lines. It estimates the patch location and size, aligns examples and takes a median reference. Bottles, boxes and bags supplied stable patches. Pins and connectors did not. The search can select an edge or a pattern without knowing whether it represents writing.

We erase portions of aligned healthy patches and train one small neural network per seed to identify missing strokes. Healthy training and validation photos contribute simulated examples and calibration, so validation is part of fitting. We require an adequate alignment, a confident prediction and a local response above the healthy maximum. The check fills only empty predictions.

## What changed?

| Measure | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Complete physical misses on bottles | 9 → 3 | 14 → 6 |
| Mean structural Dice per damaged bottle | 71.28% → 76.40% | 68.12% → 73.39% |
| Complete physical misses across five products | 44 → 38 | 45 → 37 |
| Healthy photos flagged out of 575 | 9 → 9 | 9 → 9 |

Both runs recovered bottle photos 058–063. Seed 7 additionally covered 264 of 1,687 damaged pixels on 067 and 60 of 1,544 on 082. Those two partial detections illustrate why a count of complete misses alone can overstate progress. All other products and all logical predictions stayed unchanged.

| Method | Mean structural Dice per damaged bottle, seed 42 | Seed 7 |
|---|---:|---:|
| Direct subtraction | 76.48% | 73.66% |
| Network trained on other eligible collections | 76.53% | 73.58% |
| Shared network trained on all eligible collections | 76.40% | 73.39% |

All three methods found the six missing characters. The comparison supports using an aligned reference. It gives no evidence that the network outperforms subtraction. The transfer experiment retains healthy bottle references and calibration. Test failures guided development, so an independent evaluation is still needed.

## Reproduce the check

Pass the five extracted dataset roots in the order shown. The first command refits the new stage and compares its counts with the archive. The second combines archived predictions from earlier stages and checks annotation areas against the source photos.

```bash
roots=(juice_bottle breakfast_box screw_bag pushpins splicing_connectors)
python -m normal_parts.site_glyph_check "${roots[@]}"
python -m normal_parts.site_glyph_results "${roots[@]}"
```
