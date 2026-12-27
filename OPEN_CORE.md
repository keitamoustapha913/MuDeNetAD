# Separate unusual rims from empty openings

On damaged bags 072 and 079, the incoming warning covers a ring and the empty space inside it. Removing every dark center would also erase parts of an extra washer in logical case 023. We trained two small classifiers on good photos to answer separate questions.

* Does the rim have an unusual repeating pattern? We sample brightness around a detected opening. The network practices distinguishing normal samples from versions with simulated ridges at different frequencies and angles.
* Is the opening empty? The second network learns from ordinary openings paired with inserted patches of similar mean color. We vary the size of the fill and rediscover the dark region after each edit. The classifier sees brightness at different depths and changes across the boundary.

We set each cutoff to the highest negative score on synthetic validation pairs. For compact warnings covering the center and rim, we trace the outer edge only if the first network detects unusual texture. The second network decides whether to remove the center. We preserve any warning that an earlier correction changed from the original vote. These geometric tests and the synthetic exercises remain hand designed.

## Immediate boundary measurements

The wider classifier used pixels one, two and three steps inward to describe the boundary. The decision on 072 changed with training start. Keeping the same brightness statistics and measuring the transition only across adjacent pixels reduced the feature count from 61 to 31. This was selected after inspecting benchmark behavior.

| Correction start | First group structural Dice | Fresh group structural Dice | Median over combinations | Groups above 85% |
|---|---:|---:|---:|---:|
| 42 | 86.155% | 85.039% | 84.844% | 426/924 |
| 1042 | 86.155% | 85.039% | 84.976% | 455/924 |

In the fresh group the correction removed 1,814 false pixels and 147 correct ones. Mean structural Dice per damaged photo rose from 76.765% to 77.312%. Both main groups passed all 15 pooled goals at both correction starts. Our main comparison reuses the other four products. The numbers for those products do not measure robustness to retraining.

We resampled whole photos within the good and physically damaged sets 5,000 times. The 95% interval for the pooled improvement was 0 to 1.27 percentage points for the first group and 0 to 1.24 for the fresh group. Scores exceeded 85% in 73.42% and 49.48% of resamples respectively. These intervals include zero. Neither group recovered a missed bag.

### Can it preserve dark inserts?

The two classifiers together made no changes on 96 ordinary validation openings or their filled versions for any of the three probe seeds. To exercise the rim check we also added repeating brightness changes around those openings. Each trial has 72,115 interior pixels. The two columns count pixels removed from the empty and filled versions respectively.

| Training start | Probe seed | Empty pixels removed | Insert pixels erased |
|---|---:|---:|---:|
| 42 | 42 | 41,633 | 282 |
| 42 | 13 | 42,103 | 864 |
| 42 | 31 | 44,296 | 33 |
| 1042 | 42 | 45,533 | 291 |
| 1042 | 13 | 46,285 | 302 |
| 1042 | 31 | 46,940 | 90 |

The worst loss was 1.20% of inserted pixels. The controls reuse validation photographs and automatically estimated openings. They cannot establish safety on real obstructions. On the benchmark, omitting the interior classifier and clearing every qualifying center gave identical counts. The observed benefit cannot be attributed to that classifier alone.

## Earlier comparison with wider boundary measurements

| Correction start | First group structural Dice | Fresh group structural Dice | Groups above 85% |
|---|---:|---:|---:|
| Previous, 42 | 85.684% | 84.580% | 218/924 |
| Both classifiers, 42 | 86.155% | 85.039% | 426/924 |
| Previous, 1042 | 85.684% | 84.580% | 228/924 |
| Both classifiers, 1042 | 86.042% | 84.928% | 420/924 |

Both fits improved all 924 overlapping six-model combinations. The only two changed photos were already detected. Four complete physical misses and three false alarms on good bags remain in each main group. Logical scores stayed unchanged. Without the rim classifier 252 combinations lost correct logical pixels. Trimming only the outer edges reached 84.655% on the fresh group. Removing both centers unconditionally after the rim check reached 85.039% at both starts. The second classifier preserved the center of 072 at start 1042.

This is retrospective development on the same benchmark. The combinations reuse twelve fits and are highly correlated. Passing the threshold in one comparison does not establish stable generalization.

## Reproduce

The default uses adjacent pixels. Append `--wide` to either evaluation command to use the earlier version. Run the following with the screw bag directory as ROOT. The optional folders contain the existing run 915, 916 and 917 screw-bag prediction streams.

```sh
python -m normal_parts.core_results 42
python -m normal_parts.core_results 1042
python -m normal_parts.core_results 42 ROOT RUN915 RUN916 RUN917
python -m normal_parts.core_control ROOT
python -m unittest tests.test_open_core
```

The evaluator verifies the original joint counts, checks direct masks for the two main groups on eligible images and replays earlier corrections. Modes 1, 2, 3 and 0 respectively keep the center, disable the rim classifier, always remove the center after the rim check and use both classifiers. The integrated entry point is `normal_parts.open_core.CoreInspector`.
