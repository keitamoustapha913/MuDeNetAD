# Which parts of a picture help predict one another?

A label and a liquid can tell us something about each other even when they are far apart. We tested whether a single neural network can infer useful relationships on a product excluded from its training. The algorithm receives healthy photos of that product without names, coordinates or labels for the parts.

## How the network learns

Take three healthy photos. At each of 256 grid cells, compare the first photo with the other two. Record which reference is closer and by how much. Repeat this 8,192 times. Two regions that often favor the same reference have a positive association.

The network scores each pair of cells from this association and summaries of how strongly each end varies and relates to other cells. It receives no distances or coordinates in the default setting. It distributes a total weight of one over all cells except the one being predicted. The training task is to predict the hidden cell's standardized difference in reference distances from the other cells. We minimize mean squared error using a matrix of second moments. A unit test compares this computation with the explicit prediction error.

For each rotation, four collections supply healthy training photos to estimate associations and healthy validation photos to train the network. The fifth supplies its own reference bank and associations. Its validation queries measure transfer. We run the same procedure with seeds 42 and 7.

## Healthy prediction

Each comparison below asks which of two reference patches looks more like a hidden patch. The network cannot see the hidden patch in the query. A tie gets half credit. The correlation control uses a softmax of ten times the association. The shuffled control shifts attention rows by half the grid before excluding the target. Each product contributes 8,192 comparisons of 256 cells. Repeated photos mean these decisions are correlated.

| Product omitted from neural training | Uniform weights | Correlation | Network, seeds 42 / 7 |
|---|---:|---:|---:|
| Juice bottle | 66.33% | 79.34% | 80.35% / 80.37% |
| Breakfast box | 55.59% | 67.27% | 68.78% / 68.77% |
| Screw bag | 55.06% | 67.47% | 68.54% / 68.51% |
| Pushpins | 55.48% | 64.17% | 66.98% / 66.88% |
| Splicing connectors | 56.08% | 67.96% | 68.80% / 68.80% |
| Mean | 57.71% | 69.24% | 70.69% / 70.67% |

Mean squared error fell from 0.914 for uniform weighting and 0.599 for correlation to 0.560 and 0.561. Shuffled weights gave 55.12% and 55.09% agreement. The learned weights concentrated 58.11% and 58.07% of their mass in the surrounding five by five window, compared with 8.00% for uniform weights. Nearby cells can be informative about a healthy part but may share the same defect.

## Logical localization

We repeated the [fixed-area comparison](SITE_RERANK.md) on all 561 logical photos. Each cell uses 16 references chosen by its context. Its anomaly score is the average visual distance to the four best matches among those 16. The neural version standardizes the contributions of the context cells by their healthy variation. We report the share of marked pixels found in the highest-scoring 26 cells, averaged across photos. This is a separate recall experiment, not full-detector Dice.

| Reference selection | Recall |
|---|---:|
| All references available for local matching | 35.70% |
| Nearby cells | 36.16% |
| Distant cells | 37.29% |
| All other cells, equal contribution to raw distance | 37.32% |
| Correlation weighting | 35.99% |
| Learned weights | 35.39% / 35.22% |
| Shuffled learned weights | 35.67% / 35.53% |
| Learned weights excluding a five by five window | 37.01% / 37.15% |

The uniform localization control sums raw distances. The uniform prediction control averages standardized differences. The learned method was better at healthy prediction than every baseline in that comparison. On real defects the learned weights did worse overall than shuffled weights. Excluding nearby cells improved the results but did not exceed the uniform localization control.

## Withholding the strongest links

To check whether the other parts of a defect might be influencing the match, we hid the target and all cells with more weight than a uniform share. We used the remaining cells equally. This requires no radius. The learned rule hid an average of about 15 cells per target on bags, 21 on connectors, 31 on bottles, 44 on boxes and 53 to 55 on trays.

Recall reached 36.93% and 36.79%. Hiding cells using shuffled links gave 37.10% and 37.07%. The correlation version gave 36.02%. These comparisons do not support using the learned links to choose exclusions. They also do not establish that the linked cells belong to one physical component.

For now we keep the main detector unchanged. This experiment provides evidence of transferable prediction of normal relationships. To translate that into localization we need a way to distinguish a useful independent clue from a second view of the same error. These are retrospective comparisons on a familiar benchmark.

## Reproduction

Use the five directories in order of juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors.

```bash
python -m normal_parts.site_attention_prediction "${roots[@]}"
python -m normal_parts.site_attention_check "${roots[@]}"
python -m normal_parts.site_withhold_check "${roots[@]}"
python -m unittest tests.test_site_attention
```

The first command reports squared error, agreement and local weight share for uniform, correlation, learned and shuffled predictions. The second reports mean healthy visual distance and logical recall in the order of the localization table. The third reports the number of hidden cells and logical recall for target only, fixed window, correlation, learned and shuffled exclusions. Neural options use seeds 42 and 7 in that order.
