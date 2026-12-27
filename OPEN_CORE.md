# Separate unusual rims from empty openings

On damaged bags 072 and 079, the incoming warning covers a ring and the empty space inside it. Removing every dark center would also erase parts of an extra washer in logical case 023. We trained two small classifiers on good photos to answer separate questions.

* Does the rim have an unusual repeating pattern? We sample brightness around a detected opening. The network practices distinguishing normal samples from versions with simulated ridges at different frequencies and angles.
* Is the opening empty? The second network learns from ordinary openings paired with inserted patches of similar mean color. We vary the size of the fill and rediscover the dark region after each edit. The classifier sees brightness at different depths and changes across the boundary.

We set each cutoff to the highest negative score on synthetic validation pairs. For compact warnings covering the center and rim, we trace the outer edge only if the first network detects unusual texture. The second network decides whether to remove the center. We preserve any warning that an earlier correction changed from the original vote. These geometric tests and the synthetic exercises remain hand designed.

## Results on saved predictions

| Correction start | First group structural Dice | Fresh group structural Dice | Groups above 85% |
|---|---:|---:|---:|
| Previous, 42 | 85.684% | 84.580% | 218/924 |
| Both classifiers, 42 | 86.155% | 85.039% | 426/924 |
| Previous, 1042 | 85.684% | 84.580% | 228/924 |
| Both classifiers, 1042 | 86.042% | 84.928% | 420/924 |

Both fits improved all 924 overlapping six-model combinations. The only two changed photos were already detected. Four complete physical misses and three false alarms on good bags remain in each main group. Logical scores stayed unchanged. Without the rim classifier 252 combinations lost correct logical pixels. Trimming only the outer edges reached 84.655% on the fresh group. Removing both centers unconditionally after the rim check reached 85.039% at both starts. The second classifier preserved the center of 072 at start 1042.

This is retrospective development on the same benchmark. The combinations reuse twelve fits and are highly correlated. Passing the threshold in one comparison does not establish stable generalization.

## Reproduce

Run the following with the screw bag directory as ROOT. The optional folders contain the existing run 915, 916 and 917 screw-bag prediction streams.

```sh
python -m normal_parts.core_results 42
python -m normal_parts.core_results 1042
python -m normal_parts.core_results 42 ROOT RUN915 RUN916 RUN917
python -m normal_parts.core_control ROOT
python -m unittest tests.test_open_core
```

The evaluator verifies the original joint counts, checks direct masks for the two main groups on eligible images and replays earlier corrections. Modes 1, 2, 3 and 0 respectively keep the center, disable the rim classifier, always remove the center after the rim check and use both classifiers. The integrated entry point is `normal_parts.open_core.CoreInspector`.
