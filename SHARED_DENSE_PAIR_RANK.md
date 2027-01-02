# Did the bag get the right pair?

A bag can contain two screws and still be wrong. In healthy examples the inspector found one short and one long screw. In the [previous experiment](SHARED_DENSE_SECTOR.md), the second training run missed 17 logical defects, compared with four in the first run. Several missed bags contained two short screws.

## Why the warning disappeared

The [length classifier](normal_parts/shared_dense_spans.py) used a shared cutoff for both kinds of duplicate. In both runs the same healthy validation photo, at zero-based position 30, looked like two long screws. Its weaker length score reached 14.37 / 11.58. No healthy pair had two positive short scores. The high cutoff also suppressed evidence for two short screws. A later endpoint check recovered more of those cases in the first run.

## What we changed

- **Direct** keeps the existing classifier and sets separate cutoffs for each kind of duplicate. Both parts must favor the same length more strongly than any healthy pair does in that direction.
- **Rank** learns from the [occupancy network](SHARED_DENSE_EXTENT.md). For each of 96 healthy training pairs, add up the estimated presence of material along each part. Label the larger total long and the smaller total short. A small network learns to recognize either length from a single profile. At inspection time it can assign the same length to both parts. Calibrate each direction on the 96 training and 60 validation photos.
- **Both** requires the two classifiers to agree on the duplicate type. Each review requires two positive head detections and only revisits empty predictions. When the original endpoint fit fails, use the strongest occupied prefix to estimate an early endpoint.

The training labels come from healthy pairs. An overlap or a poorly detected head can reverse these provisional labels. The shared input photos and candidate positions also mean the classifiers can make the same mistake.

## Reproduce

Run from the repository root with the vision dependencies installed. This refits the rim and length models on top of the archived tint predictions.

```sh
python -m normal_parts.shared_dense_pair_rank_report .artifacts/cross/screw_bag \
  42 shared_dense_tint_42.txt.xz 7 shared_dense_tint_7.txt.xz
python -m unittest tests.test_shared_dense_pair_rank
```

## Results on 341 test bags

Pairs below show seeds 42 and 7. A hit means at least one highlighted pixel overlaps the defect. Mean logical Dice gives each logical photo equal weight. See [the complete report](shared_dense_pair_rank.txt) for changed filenames and scores.

| Method | Logical hits / 137 | Mean logical Dice | Healthy alarms / 122 |
|---|---:|---:|---:|
| Previous | 133 / 120 | 79.326 / 72.118% | 1 / 2 |
| Direct | 133 / 128 | 79.326 / 75.774% | 1 / 2 |
| Rank | 133 / 130 | 79.326 / 76.457% | 2 / 3 |
| Both | 133 / 128 | 79.326 / 75.774% | 1 / 2 |

The separate cutoffs alone explain the eight additional logical hits in the second run. Agreement with the learned ranking removed two new warnings on damaged bags, one of which had some correct overlap. The ranking model alone recovered two further logical hits at the cost of one additional healthy alarm in each run.

The agreement check left the first run unchanged. Its gains in the second run narrow the difference between training runs. Neither run reaches 80% mean logical Dice per photo. Benchmark errors informed this study, and only screw bags qualified for the earlier inventory route. The main five-product inspector is unchanged.

For seed 7, direct calibration reduced pooled structural Dice from 74.091% to 73.172%. Requiring agreement preserved 74.091%. Pooled logical Dice rose from 94.956% to 94.983% and combined Dice from 94.580% to 94.607%. The small pooled change reflects the limited area of these eight corrections.
