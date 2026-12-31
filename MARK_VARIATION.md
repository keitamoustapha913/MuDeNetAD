# Do more varied training marks transfer to real damage?

The [contrast search](MARK_CONTRAST.md) returned a point inside all eight selected fruit defects, but no correct warning on those photos. We kept that search fixed and changed the distribution of artificial training marks. This isolates what the patch classifier learns after the search.

## Controlled comparison

Each network sees the same 351 healthy training photographs, two edited views per photo and up to 24 candidate patches per view. The earlier edit uses a quarter circle with fixed width and blur. One version paints it gray, the other halves the brightness. The alternative uses elliptical patches and curved strokes with random orientation, extent, thickness, opacity and blur. Both produce the same number of training views. Real defect labels enter scoring only.

The network ranks candidates by a raw score. Each network uses the highest score on 62 healthy validation photos as its alarm threshold. The threshold is strict. We compare scores within a network because raw scores from different fits can have different scales.

A correct first choice means the highest scoring point lies inside the annotation. A correct warning also requires that score to exceed the validation threshold. The median inside score uses the best correctly placed candidate per photo, excluding photos without any such candidate. The ranking and alarm counts include every photo, even when there are no proposals.

## Reproduction

Use the ordered roots and environment in [the setup notes](LIVE_INVENTORY.md).

```bash
python -m normal_parts.mark_variation_check "${roots[@]}"
```

Training edits use seed 815. Evaluation edits use seed 3291 on 102 separate healthy test photographs. Both networks see the same synthetic and real evaluation candidates. Each real image record gives the maximum score, whether its location was correct and the strongest correctly placed score if one existed. This is a retrospective experiment on a development benchmark.

## Real damage versus simulated strokes

Each pair lists seeds 42 and 7. Only breakfast boxes supplied this material in the previous search. The 90 real structural photos include damage elsewhere in the box. On 46 of them the search delivered at least one correct location.

| Measurement | Fixed marks | Variable marks |
|---|---:|---:|
| Alarm threshold | 5.79 / 3.53 | 2.50 / 3.80 |
| Median strongest healthy test score | −0.61 / −1.53 | −1.25 / 0.59 |
| Median inside fixed paint | 9.27 / 7.20 | 4.52 / 5.45 |
| Median inside fixed darkening | 6.47 / 4.68 | 4.44 / 4.54 |
| Median inside real damage | −3.72 / −2.70 | −0.60 / −1.31 |
| Correct first choice on real damage | 14 / 15 | 22 / 12 |
| Warnings on real damage | 3 / 2 | 10 / 8 |
| Correct warnings on real damage | 1 / 2 | 5 / 3 |
| False alarms on 102 healthy test photos | 0 / 0 | 2 / 3 |

The fixed model often scored even its best correct proposal below an ordinary healthy photo's strongest response. Simply lowering the threshold risks many false alarms. Varying the edits raised the number of correct warnings at both seeds, but also introduced false positives and did not trigger a correct warning on any of the eight selected misses. At seed 7 even the first-choice success rate declined. We kept both experiments separate from live prediction.

## Changing the evaluation shapes

On the second synthetic test, the search supplied a correct point on 74 of 102 varied paint examples and 58 of 102 varied darkening examples. Each row counts correct warnings out of all 102 examples, including those with no correct candidate.

| Evaluation edit | Trained on fixed marks | Trained on variable marks |
|---|---:|---:|
| Fixed paint | 81 / 83 | 68 / 74 |
| Fixed darkening | 42 / 59 | 57 / 52 |
| Variable paint | 5 / 4 | 60 / 63 |
| Variable darkening | 3 / 3 | 42 / 45 |

The large gain on variable marks shows how much the original network relied on the training pattern. Even a change between two simple synthetic generators made most of the original model's correct warnings disappear. Strong performance on synthetic marks from the same generator provides weak evidence for real defect detection.

The [five-product output](normal_parts_mark_variation_results.jsonl) confirms that only breakfast boxes qualified. A separate fit on breakfast boxes reproduced every real score, first-choice outcome and validation cutoff for both training methods and both seeds. These checks cover the candidate classifier alone. They do not measure pixel Dice.
